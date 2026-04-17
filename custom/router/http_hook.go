package main

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/maximhq/bifrost/core/schemas"
)

// HTTPTransportPreHook intercepts requests at the HTTP transport layer before
// any integration handler sees them. For Anthropic requests containing a
// routing label (e.g. "[gpt] ..."), it rewrites the path and body to target
// the OpenAI endpoint, allowing Bifrost's CEL routing to handle dispatch.
//
// Return (nil, nil) to continue processing with any in-place modifications.
// Return (*HTTPResponse, nil) to short-circuit with a custom response.
func HTTPTransportPreHook(ctx *schemas.BifrostContext, req *schemas.HTTPRequest) (*schemas.HTTPResponse, error) {
	// Only intercept Anthropic messages endpoint.
	if !strings.Contains(req.Path, "/anthropic/") {
		return nil, nil
	}

	// Parse body minimally to extract model and messages.
	var body struct {
		Model    string `json:"model"`
		Messages []struct {
			Role    string          `json:"role"`
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(req.Body, &body); err != nil {
		return nil, nil // cannot parse, pass through
	}

	// Find last user message content.
	var lastUserContent string
	for i := len(body.Messages) - 1; i >= 0; i-- {
		if body.Messages[i].Role != "user" {
			continue
		}
		// Content can be a plain string or an array of content blocks.
		var str string
		if err := json.Unmarshal(body.Messages[i].Content, &str); err == nil {
			lastUserContent = str
		} else {
			var blocks []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			}
			if err := json.Unmarshal(body.Messages[i].Content, &blocks); err == nil {
				for _, b := range blocks {
					if b.Type == "text" && b.Text != "" {
						lastUserContent = b.Text
						break
					}
				}
			}
		}
		break
	}

	if lastUserContent == "" {
		return nil, nil
	}

	// Check for routing label.
	matches := labelRegex.FindStringSubmatch(lastUserContent)
	if len(matches) < 2 {
		return nil, nil
	}
	label := strings.ToLower(matches[1])

	target, ok := rules[label]
	if !ok {
		return nil, nil
	}

	// Rewrite: convert Anthropic request to OpenAI format.

	// 1. Rewrite path from Anthropic to OpenAI endpoint.
	req.Path = strings.Replace(req.Path, "/anthropic/v1/messages", "/openai/v1/chat/completions", 1)

	// 2. Convert body: Anthropic Messages -> OpenAI Chat Completions.
	openaiBody := convertAnthropicToOpenAI(req.Body, target.Model, label)
	if openaiBody != nil {
		req.Body = openaiBody
	}

	// 3. Remove Anthropic-specific headers, keep Authorization.
	for k := range req.Headers {
		if strings.HasPrefix(strings.ToLower(k), "anthropic-") {
			delete(req.Headers, k)
		}
	}
	delete(req.Headers, "x-api-key")

	// 4. Remove beta query param.
	delete(req.Query, "beta")

	// 5. Store label in context for downstream hooks (PreLLMHook uses this).
	ctx.SetValue(schemas.BifrostContextKey("route_label"), label)

	fmt.Printf("[Router Plugin] HTTP rewrite: %s -> openai/%s (label=%s)\n", body.Model, target.Model, label)

	return nil, nil // continue processing with rewritten request
}

// convertAnthropicToOpenAI transforms an Anthropic Messages API body into
// an OpenAI Chat Completions API body. It handles:
//   - model replacement
//   - system prompt promotion (top-level -> messages array)
//   - label stripping from user content
//   - content block flattening (array of text blocks -> plain string)
//   - Anthropic-specific field removal
func convertAnthropicToOpenAI(body []byte, targetModel, label string) []byte {
	var raw map[string]interface{}
	if err := json.Unmarshal(body, &raw); err != nil {
		return nil
	}

	openai := make(map[string]interface{})

	// Set target model.
	openai["model"] = targetModel

	// Build messages array for OpenAI.
	var messages []map[string]interface{}

	// Promote system prompt: Anthropic has top-level "system" field.
	if sys, ok := raw["system"]; ok {
		systemContent := extractSystemContent(sys)
		if systemContent != "" {
			messages = append(messages, map[string]interface{}{
				"role":    "system",
				"content": systemContent,
			})
		}
	}

	// Convert messages.
	if rawMsgs, ok := raw["messages"].([]interface{}); ok {
		for i, m := range rawMsgs {
			msg, ok := m.(map[string]interface{})
			if !ok {
				continue
			}
			role, _ := msg["role"].(string)
			content := flattenContent(msg["content"])

			// Strip label from the last user message.
			isLastUser := false
			if role == "user" {
				isLastUser = true
				for j := i + 1; j < len(rawMsgs); j++ {
					if nextMsg, ok := rawMsgs[j].(map[string]interface{}); ok {
						if nextRole, _ := nextMsg["role"].(string); nextRole == "user" {
							isLastUser = false
							break
						}
					}
				}
			}

			if isLastUser && label != "" {
				content = labelRegex.ReplaceAllString(content, "")
			}

			messages = append(messages, map[string]interface{}{
				"role":    role,
				"content": content,
			})
		}
	}

	openai["messages"] = messages

	// Copy common fields.
	for _, field := range []string{"max_tokens", "temperature", "top_p", "stream"} {
		if v, ok := raw[field]; ok {
			openai[field] = v
		}
	}

	// Convert stop_sequences -> stop (Anthropic -> OpenAI naming).
	if stopSeqs, ok := raw["stop_sequences"]; ok {
		openai["stop"] = stopSeqs
	}

	result, err := json.Marshal(openai)
	if err != nil {
		return nil
	}
	return result
}

// extractSystemContent handles Anthropic system content which can be either
// a plain string or an array of content blocks.
func extractSystemContent(sys interface{}) string {
	// Plain string.
	if str, ok := sys.(string); ok {
		return str
	}
	// Array of content blocks.
	if blocks, ok := sys.([]interface{}); ok {
		var parts []string
		for _, block := range blocks {
			if b, ok := block.(map[string]interface{}); ok {
				if t, _ := b["type"].(string); t == "text" {
					if text, ok := b["text"].(string); ok {
						parts = append(parts, text)
					}
				}
			}
		}
		return strings.Join(parts, "\n")
	}
	return ""
}

// flattenContent converts Anthropic content (string or content block array)
// to a plain string suitable for OpenAI.
func flattenContent(content interface{}) string {
	// Already a string.
	if str, ok := content.(string); ok {
		return str
	}
	// Array of content blocks.
	if blocks, ok := content.([]interface{}); ok {
		var parts []string
		for _, block := range blocks {
			if b, ok := block.(map[string]interface{}); ok {
				if t, _ := b["type"].(string); t == "text" {
					if text, ok := b["text"].(string); ok {
						parts = append(parts, text)
					}
				}
			}
		}
		return strings.Join(parts, "\n")
	}
	return fmt.Sprintf("%v", content)
}
