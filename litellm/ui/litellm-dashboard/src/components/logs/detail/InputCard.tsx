/**
 * InputCard - Displays all input messages with token count and cost
 * Datadog-style: header with icon/metrics, content below
 */

import { useState } from "react";
import { useTranslation } from "react-i18next";
import { copyToClipboard } from "@/utils/dataUtils";
import { ParsedMessage } from "./prettyMessagesTypes";
import { SectionHeader } from "./SectionHeader";
import { CollapsibleMessage } from "./CollapsibleMessage";
import { HistoryTree } from "./HistoryTree";
import { SimpleMessageBlock } from "./SimpleMessageBlock";
import { groupInputMessages, runtimeContextLabel, splitSenderMetadata } from "./inputMessages";

interface InputCardProps {
  messages: ParsedMessage[];
  promptTokens?: number;
  inputCost?: number;
}

export function InputCard({ messages, promptTokens, inputCost }: InputCardProps) {
  const [isCollapsed, setIsCollapsed] = useState(false);
  const { t } = useTranslation();

  if (messages.length === 0) {
    return null;
  }

  const { system, history, current, contexts } = groupInputMessages(messages);
  const currentText = current && splitSenderMetadata(current);

  const handleCopy = () => {
    const content = currentText?.content ?? "";
    void copyToClipboard(content, t("logs.detail.inputCard.copied"));
  };

  return (
    <div className="mb-2 overflow-hidden rounded-[6px] border border-border">
      {/* Datadog-style Header */}
      <SectionHeader
        type="input"
        tokens={promptTokens}
        cost={inputCost}
        onCopy={handleCopy}
        isCollapsed={isCollapsed}
        onToggleCollapse={() => setIsCollapsed(!isCollapsed)}
      />

      <div hidden={isCollapsed} className="px-4 py-3">
        {system && (
          <CollapsibleMessage
            label={system.role.toUpperCase()}
            content={system.content}
            defaultExpanded={system.content.length < 200}
          />
        )}
        <HistoryTree messages={history} />
        {current && (
          <SimpleMessageBlock label={current.role.toUpperCase()} {...currentText} toolCalls={current.toolCalls} />
        )}
        {contexts.map((context, index) => (
          <div key={index} className="mt-2">
            <CollapsibleMessage label={runtimeContextLabel} content={context.content} />
          </div>
        ))}
      </div>
    </div>
  );
}
