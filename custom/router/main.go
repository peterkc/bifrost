package main

import (
	"encoding/json"
	"fmt"

	"github.com/maximhq/bifrost/core/schemas"
)

// RoutingRule maps a label to a target provider and model.
type RoutingRule struct {
	Provider string `json:"provider"`
	Model    string `json:"model"`
}

var rules map[string]RoutingRule

// Init is called when the plugin is loaded (optional).
// Expects config to contain a "rules" map[string]RoutingRule.
func Init(config any) error {
	rules = make(map[string]RoutingRule)

	configMap, ok := config.(map[string]interface{})
	if !ok {
		return nil
	}

	rulesRaw, ok := configMap["rules"]
	if !ok {
		return nil
	}

	// Re-marshal then unmarshal to cleanly parse nested config.
	data, err := json.Marshal(rulesRaw)
	if err != nil {
		return fmt.Errorf("router plugin: failed to marshal rules config: %w", err)
	}

	if err := json.Unmarshal(data, &rules); err != nil {
		return fmt.Errorf("router plugin: failed to parse rules config: %w", err)
	}

	fmt.Printf("[Router Plugin] Loaded %d routing rules\n", len(rules))
	return nil
}

// GetName returns the name of the plugin (required).
func GetName() string {
	return "router"
}

// PreLLMHook intercepts requests before the LLM provider call.
// If the BifrostContext contains a "route_label" value (set by the transport
// layer), it rewrites the provider and model according to the matching rule
// and strips the label prefix from the user message.
func PreLLMHook(ctx *schemas.BifrostContext, req *schemas.BifrostRequest) (*schemas.BifrostRequest, *schemas.LLMPluginShortCircuit, error) {
	if req == nil || req.ChatRequest == nil {
		return req, nil, nil
	}

	label, _ := ctx.Value(schemas.BifrostContextKey("route_label")).(string)
	if label == "" {
		return req, nil, nil
	}

	rule, ok := rules[label]
	if !ok {
		return req, nil, nil
	}

	req.ChatRequest.Provider = schemas.ModelProvider(rule.Provider)
	req.ChatRequest.Model = rule.Model

	// Strip the [label] prefix from the last user message.
	stripLabelFromInput(req.ChatRequest.Input, label)

	return req, nil, nil
}

// PostLLMHook is called after the LLM provider responds.
// No modifications needed for routing; pass through unchanged.
func PostLLMHook(ctx *schemas.BifrostContext, resp *schemas.BifrostResponse, bifrostErr *schemas.BifrostError) (*schemas.BifrostResponse, *schemas.BifrostError, error) {
	return resp, bifrostErr, nil
}

// Cleanup is called when the plugin is unloaded (required).
func Cleanup() error {
	return nil
}
