package main

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/maximhq/bifrost/core/schemas"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// helper to create a string pointer
func strPtr(s string) *string { return &s }

// helper to build a BifrostRequest with a single user message (string content)
func makeChatRequest(provider, model, userMsg string) *schemas.BifrostRequest {
	return &schemas.BifrostRequest{
		ChatRequest: &schemas.BifrostChatRequest{
			Provider: schemas.ModelProvider(provider),
			Model:    model,
			Input: []schemas.ChatMessage{
				{
					Role:    schemas.ChatMessageRoleUser,
					Content: &schemas.ChatMessageContent{ContentStr: strPtr(userMsg)},
				},
			},
		},
	}
}

// helper to build a BifrostRequest with structured content blocks
func makeChatRequestWithBlocks(provider, model, text string) *schemas.BifrostRequest {
	return &schemas.BifrostRequest{
		ChatRequest: &schemas.BifrostChatRequest{
			Provider: schemas.ModelProvider(provider),
			Model:    model,
			Input: []schemas.ChatMessage{
				{
					Role: schemas.ChatMessageRoleUser,
					Content: &schemas.ChatMessageContent{
						ContentBlocks: []schemas.ChatContentBlock{
							{Type: "text", Text: strPtr(text)},
						},
					},
				},
			},
		},
	}
}

func newTestContext() *schemas.BifrostContext {
	return schemas.NewBifrostContext(context.Background(), schemas.NoDeadline)
}

func setupRules() {
	rules = map[string]RoutingRule{
		"gpt": {
			Provider: "openai",
			Model:    "gpt-4o",
		},
		"gemini": {
			Provider: "google",
			Model:    "gemini-2.5-pro",
		},
	}
}

func TestPreLLMHook_GPTLabel(t *testing.T) {
	setupRules()
	ctx := newTestContext()
	ctx.SetValue(schemas.BifrostContextKey("route_label"), "gpt")
	req := makeChatRequest("anthropic", "claude-sonnet-4-20250514", "[gpt] explain X")

	result, sc, err := PreLLMHook(ctx, req)

	require.NoError(t, err)
	assert.Nil(t, sc, "should not short-circuit")
	assert.Equal(t, schemas.ModelProvider("openai"), result.ChatRequest.Provider)
	assert.Equal(t, "gpt-4o", result.ChatRequest.Model)
	assert.Equal(t, "explain X", *result.ChatRequest.Input[0].Content.ContentStr)
}

func TestPreLLMHook_GeminiLabel(t *testing.T) {
	setupRules()
	ctx := newTestContext()
	ctx.SetValue(schemas.BifrostContextKey("route_label"), "gemini")
	req := makeChatRequest("anthropic", "claude-sonnet-4-20250514", "[gemini] summarize this")

	result, sc, err := PreLLMHook(ctx, req)

	require.NoError(t, err)
	assert.Nil(t, sc)
	assert.Equal(t, schemas.ModelProvider("google"), result.ChatRequest.Provider)
	assert.Equal(t, "gemini-2.5-pro", result.ChatRequest.Model)
	assert.Equal(t, "summarize this", *result.ChatRequest.Input[0].Content.ContentStr)
}

func TestPreLLMHook_NoLabel(t *testing.T) {
	setupRules()
	ctx := newTestContext()
	// No route_label in context
	req := makeChatRequest("anthropic", "claude-sonnet-4-20250514", "explain X")

	result, sc, err := PreLLMHook(ctx, req)

	require.NoError(t, err)
	assert.Nil(t, sc)
	// Provider and model should remain unchanged
	assert.Equal(t, schemas.ModelProvider("anthropic"), result.ChatRequest.Provider)
	assert.Equal(t, "claude-sonnet-4-20250514", result.ChatRequest.Model)
	assert.Equal(t, "explain X", *result.ChatRequest.Input[0].Content.ContentStr)
}

func TestPreLLMHook_UnknownLabel(t *testing.T) {
	setupRules()
	ctx := newTestContext()
	ctx.SetValue(schemas.BifrostContextKey("route_label"), "unknown")
	req := makeChatRequest("anthropic", "claude-sonnet-4-20250514", "[unknown] explain X")

	result, sc, err := PreLLMHook(ctx, req)

	require.NoError(t, err)
	assert.Nil(t, sc)
	// No matching rule: provider and model stay as-is
	assert.Equal(t, schemas.ModelProvider("anthropic"), result.ChatRequest.Provider)
	assert.Equal(t, "claude-sonnet-4-20250514", result.ChatRequest.Model)
}

func TestPreLLMHook_NilRequest(t *testing.T) {
	setupRules()
	ctx := newTestContext()

	result, sc, err := PreLLMHook(ctx, nil)

	require.NoError(t, err)
	assert.Nil(t, sc)
	assert.Nil(t, result)
}

func TestPreLLMHook_NilChatRequest(t *testing.T) {
	setupRules()
	ctx := newTestContext()
	req := &schemas.BifrostRequest{ChatRequest: nil}

	result, sc, err := PreLLMHook(ctx, req)

	require.NoError(t, err)
	assert.Nil(t, sc)
	assert.NotNil(t, result)
}

func TestPreLLMHook_EmptyMessages(t *testing.T) {
	setupRules()
	ctx := newTestContext()
	ctx.SetValue(schemas.BifrostContextKey("route_label"), "gpt")
	req := &schemas.BifrostRequest{
		ChatRequest: &schemas.BifrostChatRequest{
			Provider: schemas.ModelProvider("anthropic"),
			Model:    "claude-sonnet-4-20250514",
			Input:    []schemas.ChatMessage{},
		},
	}

	result, sc, err := PreLLMHook(ctx, req)

	require.NoError(t, err)
	assert.Nil(t, sc)
	// With empty messages, rule matches but stripLabel is a no-op
	assert.Equal(t, schemas.ModelProvider("openai"), result.ChatRequest.Provider)
	assert.Equal(t, "gpt-4o", result.ChatRequest.Model)
}

func TestStripLabel_ContentStr(t *testing.T) {
	msg := "[gpt] explain X"
	input := []schemas.ChatMessage{
		{
			Role:    schemas.ChatMessageRoleUser,
			Content: &schemas.ChatMessageContent{ContentStr: &msg},
		},
	}

	stripLabelFromInput(input, "gpt")

	assert.Equal(t, "explain X", *input[0].Content.ContentStr)
}

func TestStripLabel_ContentBlocks(t *testing.T) {
	text := "[gemini] summarize this"
	input := []schemas.ChatMessage{
		{
			Role: schemas.ChatMessageRoleUser,
			Content: &schemas.ChatMessageContent{
				ContentBlocks: []schemas.ChatContentBlock{
					{Type: "text", Text: &text},
				},
			},
		},
	}

	stripLabelFromInput(input, "gemini")

	assert.Equal(t, "summarize this", *input[0].Content.ContentBlocks[0].Text)
}

func TestStripLabel_NilContent(t *testing.T) {
	input := []schemas.ChatMessage{
		{
			Role:    schemas.ChatMessageRoleUser,
			Content: nil,
		},
	}

	// Should not panic
	assert.NotPanics(t, func() {
		stripLabelFromInput(input, "gpt")
	})
}

func TestStripLabel_EmptyInput(t *testing.T) {
	var input []schemas.ChatMessage

	// Should not panic
	assert.NotPanics(t, func() {
		stripLabelFromInput(input, "gpt")
	})
}

func TestStripLabel_SkipsNonUserMessages(t *testing.T) {
	assistantMsg := "I can help with that"
	userMsg := "[gpt] explain X"
	input := []schemas.ChatMessage{
		{
			Role:    schemas.ChatMessageRoleUser,
			Content: &schemas.ChatMessageContent{ContentStr: strPtr("first message")},
		},
		{
			Role:    schemas.ChatMessageRoleAssistant,
			Content: &schemas.ChatMessageContent{ContentStr: &assistantMsg},
		},
		{
			Role:    schemas.ChatMessageRoleUser,
			Content: &schemas.ChatMessageContent{ContentStr: &userMsg},
		},
	}

	stripLabelFromInput(input, "gpt")

	// Only the LAST user message should be stripped
	assert.Equal(t, "first message", *input[0].Content.ContentStr)
	assert.Equal(t, "I can help with that", *input[1].Content.ContentStr)
	assert.Equal(t, "explain X", *input[2].Content.ContentStr)
}

func TestPostLLMHook_PassThrough(t *testing.T) {
	ctx := newTestContext()
	resp := &schemas.BifrostResponse{}

	result, bifrostErr, err := PostLLMHook(ctx, resp, nil)

	require.NoError(t, err)
	assert.Equal(t, resp, result)
	assert.Nil(t, bifrostErr)
}

func TestPreLLMHook_ContentBlocksRouting(t *testing.T) {
	setupRules()
	ctx := newTestContext()
	ctx.SetValue(schemas.BifrostContextKey("route_label"), "gpt")
	req := makeChatRequestWithBlocks("anthropic", "claude-sonnet-4-20250514", "[gpt] explain X")

	result, sc, err := PreLLMHook(ctx, req)

	require.NoError(t, err)
	assert.Nil(t, sc)
	assert.Equal(t, schemas.ModelProvider("openai"), result.ChatRequest.Provider)
	assert.Equal(t, "gpt-4o", result.ChatRequest.Model)
	assert.Equal(t, "explain X", *result.ChatRequest.Input[0].Content.ContentBlocks[0].Text)
}

// ============================================================================
// HTTPTransportPreHook Tests
// ============================================================================

// makeHTTPRequest builds an HTTPRequest with an Anthropic-format JSON body.
func makeHTTPRequest(path, model, userContent string, system string) *schemas.HTTPRequest {
	body := map[string]interface{}{
		"model":      model,
		"max_tokens": 1024,
		"messages": []map[string]interface{}{
			{"role": "user", "content": userContent},
		},
		"stream": true,
	}
	if system != "" {
		body["system"] = system
	}
	b, _ := json.Marshal(body)
	return &schemas.HTTPRequest{
		Method:  "POST",
		Path:    path,
		Headers: map[string]string{"anthropic-version": "2024-01-01", "content-type": "application/json"},
		Query:   map[string]string{},
		Body:    b,
	}
}

func TestHTTPTransportPreHook_LabeledAnthropicRequest(t *testing.T) {
	setupRules()
	ctx := newTestContext()
	req := makeHTTPRequest("/anthropic/v1/messages", "claude-sonnet-4-20250514", "[gpt] What is 2+2?", "You are helpful")

	resp, err := HTTPTransportPreHook(ctx, req)

	require.NoError(t, err)
	assert.Nil(t, resp, "should not short-circuit")

	// Path rewritten to OpenAI.
	assert.Equal(t, "/openai/v1/chat/completions", req.Path)

	// Anthropic-specific headers removed.
	_, hasAnthropicVersion := req.Headers["anthropic-version"]
	assert.False(t, hasAnthropicVersion, "anthropic-version header should be removed")

	// Context should have the label.
	label, _ := ctx.Value(schemas.BifrostContextKey("route_label")).(string)
	assert.Equal(t, "gpt", label)

	// Body should be valid OpenAI format.
	var openaiBody map[string]interface{}
	require.NoError(t, json.Unmarshal(req.Body, &openaiBody))
	assert.Equal(t, "gpt-4o", openaiBody["model"])

	// Check messages: system + user (label stripped).
	msgs, ok := openaiBody["messages"].([]interface{})
	require.True(t, ok)
	require.Len(t, msgs, 2, "system + user messages")

	systemMsg := msgs[0].(map[string]interface{})
	assert.Equal(t, "system", systemMsg["role"])
	assert.Equal(t, "You are helpful", systemMsg["content"])

	userMsg := msgs[1].(map[string]interface{})
	assert.Equal(t, "user", userMsg["role"])
	assert.Equal(t, "What is 2+2?", userMsg["content"], "label should be stripped")
}

func TestHTTPTransportPreHook_NoLabel(t *testing.T) {
	setupRules()
	ctx := newTestContext()
	req := makeHTTPRequest("/anthropic/v1/messages", "claude-sonnet-4-20250514", "What is 2+2?", "")
	originalPath := req.Path
	originalBody := make([]byte, len(req.Body))
	copy(originalBody, req.Body)

	resp, err := HTTPTransportPreHook(ctx, req)

	require.NoError(t, err)
	assert.Nil(t, resp)

	// No rewrite should happen.
	assert.Equal(t, originalPath, req.Path)
	assert.Equal(t, originalBody, req.Body)
}

func TestHTTPTransportPreHook_NonAnthropicPath(t *testing.T) {
	setupRules()
	ctx := newTestContext()
	// OpenAI path -- should be ignored entirely.
	body, _ := json.Marshal(map[string]interface{}{
		"model":    "gpt-4o",
		"messages": []map[string]interface{}{{"role": "user", "content": "[gpt] test"}},
	})
	req := &schemas.HTTPRequest{
		Method:  "POST",
		Path:    "/openai/v1/chat/completions",
		Headers: map[string]string{"content-type": "application/json"},
		Query:   map[string]string{},
		Body:    body,
	}
	originalPath := req.Path

	resp, err := HTTPTransportPreHook(ctx, req)

	require.NoError(t, err)
	assert.Nil(t, resp)
	assert.Equal(t, originalPath, req.Path, "non-anthropic path should not be rewritten")
}

func TestHTTPTransportPreHook_UnknownLabel(t *testing.T) {
	setupRules()
	ctx := newTestContext()
	req := makeHTTPRequest("/anthropic/v1/messages", "claude-sonnet-4-20250514", "[unknown] What is 2+2?", "")
	originalPath := req.Path

	resp, err := HTTPTransportPreHook(ctx, req)

	require.NoError(t, err)
	assert.Nil(t, resp)
	assert.Equal(t, originalPath, req.Path, "unknown label should not trigger rewrite")
}

func TestHTTPTransportPreHook_ContentBlocks(t *testing.T) {
	setupRules()
	ctx := newTestContext()

	// Body with content blocks instead of plain string.
	body, _ := json.Marshal(map[string]interface{}{
		"model":      "claude-sonnet-4-20250514",
		"max_tokens": 1024,
		"messages": []map[string]interface{}{
			{
				"role": "user",
				"content": []map[string]interface{}{
					{"type": "text", "text": "[gpt] What is 2+2?"},
				},
			},
		},
	})
	req := &schemas.HTTPRequest{
		Method:  "POST",
		Path:    "/anthropic/v1/messages",
		Headers: map[string]string{"anthropic-version": "2024-01-01"},
		Query:   map[string]string{},
		Body:    body,
	}

	resp, err := HTTPTransportPreHook(ctx, req)

	require.NoError(t, err)
	assert.Nil(t, resp)
	assert.Equal(t, "/openai/v1/chat/completions", req.Path)

	label, _ := ctx.Value(schemas.BifrostContextKey("route_label")).(string)
	assert.Equal(t, "gpt", label)
}

func TestHTTPTransportPreHook_RemovesAnthropicHeaders(t *testing.T) {
	setupRules()
	ctx := newTestContext()
	req := makeHTTPRequest("/anthropic/v1/messages", "claude-sonnet-4-20250514", "[gpt] test", "")
	req.Headers["x-api-key"] = "sk-ant-123"
	req.Headers["anthropic-beta"] = "messages-2024-01-01"
	req.Headers["authorization"] = "Bearer sk-openai-123"

	_, err := HTTPTransportPreHook(ctx, req)

	require.NoError(t, err)

	_, hasAPIKey := req.Headers["x-api-key"]
	assert.False(t, hasAPIKey, "x-api-key should be removed")

	_, hasBeta := req.Headers["anthropic-beta"]
	assert.False(t, hasBeta, "anthropic-beta should be removed")

	assert.Equal(t, "Bearer sk-openai-123", req.Headers["authorization"], "authorization should be preserved")
}

func TestHTTPTransportPreHook_RemovesBetaQueryParam(t *testing.T) {
	setupRules()
	ctx := newTestContext()
	req := makeHTTPRequest("/anthropic/v1/messages", "claude-sonnet-4-20250514", "[gpt] test", "")
	req.Query["beta"] = "messages-2024-01-01"

	_, err := HTTPTransportPreHook(ctx, req)

	require.NoError(t, err)
	_, hasBeta := req.Query["beta"]
	assert.False(t, hasBeta, "beta query param should be removed")
}

// ============================================================================
// convertAnthropicToOpenAI Tests
// ============================================================================

func TestConvertAnthropicToOpenAI_SystemPromptMoved(t *testing.T) {
	body, _ := json.Marshal(map[string]interface{}{
		"model":      "claude-sonnet-4-20250514",
		"max_tokens": 16000,
		"system":     "You are helpful",
		"messages": []map[string]interface{}{
			{"role": "user", "content": "[gpt] What is 2+2?"},
		},
		"stream": true,
	})

	result := convertAnthropicToOpenAI(body, "gpt-4o", "gpt")
	require.NotNil(t, result)

	var openai map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &openai))

	assert.Equal(t, "gpt-4o", openai["model"])
	assert.Equal(t, true, openai["stream"])

	msgs := openai["messages"].([]interface{})
	require.Len(t, msgs, 2)

	// First message should be the promoted system prompt.
	sysMsg := msgs[0].(map[string]interface{})
	assert.Equal(t, "system", sysMsg["role"])
	assert.Equal(t, "You are helpful", sysMsg["content"])

	// Second message should have label stripped.
	userMsg := msgs[1].(map[string]interface{})
	assert.Equal(t, "user", userMsg["role"])
	assert.Equal(t, "What is 2+2?", userMsg["content"])
}

func TestConvertAnthropicToOpenAI_LabelStrippedFromContent(t *testing.T) {
	body, _ := json.Marshal(map[string]interface{}{
		"model": "claude-sonnet-4-20250514",
		"messages": []map[string]interface{}{
			{"role": "user", "content": "First message"},
			{"role": "assistant", "content": "Sure"},
			{"role": "user", "content": "[gemini] Summarize this"},
		},
	})

	result := convertAnthropicToOpenAI(body, "gemini-2.5-pro", "gemini")
	require.NotNil(t, result)

	var openai map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &openai))

	msgs := openai["messages"].([]interface{})
	require.Len(t, msgs, 3)

	// First user message should NOT be stripped (not the last user message).
	firstUser := msgs[0].(map[string]interface{})
	assert.Equal(t, "First message", firstUser["content"])

	// Last user message should have label stripped.
	lastUser := msgs[2].(map[string]interface{})
	assert.Equal(t, "Summarize this", lastUser["content"])
}

func TestConvertAnthropicToOpenAI_NoSystemPrompt(t *testing.T) {
	body, _ := json.Marshal(map[string]interface{}{
		"model": "claude-sonnet-4-20250514",
		"messages": []map[string]interface{}{
			{"role": "user", "content": "[gpt] Hello"},
		},
	})

	result := convertAnthropicToOpenAI(body, "gpt-4o", "gpt")
	require.NotNil(t, result)

	var openai map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &openai))

	msgs := openai["messages"].([]interface{})
	require.Len(t, msgs, 1, "no system prompt means only user message")
	assert.Equal(t, "user", msgs[0].(map[string]interface{})["role"])
}

func TestConvertAnthropicToOpenAI_StopSequences(t *testing.T) {
	body, _ := json.Marshal(map[string]interface{}{
		"model":          "claude-sonnet-4-20250514",
		"stop_sequences": []string{"END", "STOP"},
		"messages": []map[string]interface{}{
			{"role": "user", "content": "[gpt] test"},
		},
	})

	result := convertAnthropicToOpenAI(body, "gpt-4o", "gpt")
	require.NotNil(t, result)

	var openai map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &openai))

	// stop_sequences should be mapped to "stop".
	stop, ok := openai["stop"]
	assert.True(t, ok, "stop field should exist")
	stopArr := stop.([]interface{})
	assert.Len(t, stopArr, 2)

	// anthropic_version and metadata should not be present.
	_, hasAnthropicVersion := openai["anthropic_version"]
	assert.False(t, hasAnthropicVersion)
}

func TestConvertAnthropicToOpenAI_SystemBlockArray(t *testing.T) {
	body, _ := json.Marshal(map[string]interface{}{
		"model": "claude-sonnet-4-20250514",
		"system": []map[string]interface{}{
			{"type": "text", "text": "You are a helpful assistant."},
			{"type": "text", "text": "Be concise."},
		},
		"messages": []map[string]interface{}{
			{"role": "user", "content": "[gpt] test"},
		},
	})

	result := convertAnthropicToOpenAI(body, "gpt-4o", "gpt")
	require.NotNil(t, result)

	var openai map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &openai))

	msgs := openai["messages"].([]interface{})
	require.Len(t, msgs, 2)

	sysMsg := msgs[0].(map[string]interface{})
	assert.Equal(t, "system", sysMsg["role"])
	assert.Equal(t, "You are a helpful assistant.\nBe concise.", sysMsg["content"])
}

func TestConvertAnthropicToOpenAI_ContentBlocksFlatten(t *testing.T) {
	body, _ := json.Marshal(map[string]interface{}{
		"model": "claude-sonnet-4-20250514",
		"messages": []map[string]interface{}{
			{
				"role": "user",
				"content": []map[string]interface{}{
					{"type": "text", "text": "[gpt] Hello"},
					{"type": "text", "text": "World"},
				},
			},
		},
	})

	result := convertAnthropicToOpenAI(body, "gpt-4o", "gpt")
	require.NotNil(t, result)

	var openai map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &openai))

	msgs := openai["messages"].([]interface{})
	require.Len(t, msgs, 1)

	userMsg := msgs[0].(map[string]interface{})
	// Content blocks are flattened and label is stripped from the combined text.
	content := userMsg["content"].(string)
	assert.NotContains(t, content, "[gpt]", "label should be stripped after flattening")
}
