import { useTranslation } from "react-i18next";

const DetectorUsage = ({ usage }: { usage: Record<string, number> }) => {
  const { t } = useTranslation();
  const detectors = [
    ["llm", "LLM"],
    ["onnx", "ONNX"],
    ["vision", t("logs.detail.guardrails.detector.vision")],
  ];
  const metrics = [
    ["calls", t("logs.detail.guardrails.detector.calls")],
    ["failures", t("logs.detail.guardrails.detector.failures")],
    ["cache_hits", t("logs.detail.guardrails.detector.cacheHits")],
    ["latency_ms", t("logs.detail.guardrails.detector.latency")],
    ["prompt_tokens", t("logs.detail.guardrails.detector.promptTokens")],
    ["completion_tokens", t("logs.detail.guardrails.detector.completionTokens")],
    ["total_tokens", t("logs.detail.guardrails.detector.totalTokens")],
  ];

  return detectors.map(([prefix, name]) => {
    const reported = metrics.filter(([key]) => Number.isFinite(usage[`${prefix}_${key}`]));
    if (!reported.length) return null;
    return (
      <section key={prefix} aria-label={name} className="mb-2 rounded-lg bg-muted p-3 text-sm">
        <h5 className="mb-2 font-medium text-foreground">{name}</h5>
        <dl className="flex flex-wrap gap-x-6 gap-y-2">
          {reported.map(([key, label]) => (
            <div key={key}>
              <dt className="text-xs text-muted-foreground">{label}</dt>
              <dd className="font-mono">{usage[`${prefix}_${key}`]}</dd>
            </div>
          ))}
        </dl>
      </section>
    );
  });
};

export default DetectorUsage;
