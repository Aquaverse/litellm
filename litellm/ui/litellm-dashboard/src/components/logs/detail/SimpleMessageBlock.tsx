/**
 * SimpleMessageBlock - Message body with optional sender metadata
 * Used for messages in tree view and last user message
 */

import { cn } from "@/lib/cva.config";
import { ToolCall } from "./prettyMessagesTypes";
import { SimpleToolCallBlock } from "./SimpleToolCallBlock";
import { CollapsibleMessage } from "./CollapsibleMessage";
import { senderLabel } from "./inputMessages";

interface SimpleMessageBlockProps {
  label: string;
  content?: string;
  senderMetadata?: string;
  toolCalls?: ToolCall[];
  isCompact?: boolean;
}

export function SimpleMessageBlock({
  label,
  content,
  senderMetadata,
  toolCalls,
  isCompact = false,
}: SimpleMessageBlockProps) {
  const displayContent = content === "null" && !senderMetadata ? null : content;
  const hasToolCalls = toolCalls && toolCalls.length > 0;

  if (!displayContent && !senderMetadata && !hasToolCalls) {
    return null;
  }

  return (
    <div className={cn(isCompact && "mb-2")}>
      <span className="mb-[3px] block text-[10px] uppercase tracking-[0.5px] text-muted-foreground">{label}</span>
      {senderMetadata && <CollapsibleMessage label={senderLabel} content={senderMetadata} />}

      {displayContent && (
        <div
          className={cn(
            "whitespace-pre-wrap break-words text-[13px] leading-[1.7] text-foreground",
            hasToolCalls && "mb-1.5",
          )}
        >
          {displayContent}
        </div>
      )}

      {/* Inline tool calls for assistant messages in history */}
      {hasToolCalls && (
        <div>
          {toolCalls.map((tc, index) => (
            <SimpleToolCallBlock key={tc.id || index} tool={tc} compact={isCompact} />
          ))}
        </div>
      )}
    </div>
  );
}
