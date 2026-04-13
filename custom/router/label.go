package main

import (
	"regexp"

	"github.com/maximhq/bifrost/core/schemas"
)

var labelRegex = regexp.MustCompile(`^\[(\w+)\]\s*`)

// stripLabelFromInput removes the "[label] " prefix from the last user
// message's text content. Handles both ContentStr (plain string) and
// ContentBlocks (structured content array) representations.
func stripLabelFromInput(input []schemas.ChatMessage, label string) {
	for i := len(input) - 1; i >= 0; i-- {
		if input[i].Role != schemas.ChatMessageRoleUser {
			continue
		}
		if input[i].Content == nil {
			break
		}

		// Handle plain string content.
		if input[i].Content.ContentStr != nil {
			stripped := labelRegex.ReplaceAllString(*input[i].Content.ContentStr, "")
			input[i].Content.ContentStr = &stripped
			break
		}

		// Handle structured content blocks -- strip from the first text block.
		for j := range input[i].Content.ContentBlocks {
			if input[i].Content.ContentBlocks[j].Text != nil {
				stripped := labelRegex.ReplaceAllString(*input[i].Content.ContentBlocks[j].Text, "")
				input[i].Content.ContentBlocks[j].Text = &stripped
				break
			}
		}
		break
	}
}
