package main

import (
	"context"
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
