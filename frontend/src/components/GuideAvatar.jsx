import { useEffect } from "react";

export const TOUR_STEPS = [
  {
    id: "welcome",
    tab: null,
    badge: "Welcome Tour",
    title: "Namaste! I'm Zia, your Order Intelligence Guide",
    body: "First time here? Give me 20 seconds to walk you through our 3 live workspaces so you can explore ETA predictions, policy support, and telemetry effortlessly.",
    tip: "You can switch tabs anytime or replay this tour from the header."
  },
  {
    id: "predict",
    tab: "predict",
    badge: "Section 1 of 3",
    title: "Order Simulator — ETA & Cancel Risk",
    body: "Pick a preset scenario or tweak city, weather, distance, rider load, and payment mode. You'll instantly see predicted delivery minutes, cancellation risk %, and the recommended operational action.",
    tip: "Try switching Weather to Heavy Rain or Payment Mode to COD to watch the risk meter react live."
  },
  {
    id: "support",
    tab: "support",
    badge: "Section 2 of 3",
    title: "Support Assistant — English & Hinglish RAG",
    body: "Say hi or ask Zomato policy questions in English or Hinglish. If details are missing (like why a refund is needed), the assistant asks a quick follow-up before answering—protected by injection & PII guardrails.",
    tip: "Click the 'Hinglish refund' chip or inspect the Guardrail Trace under any answer."
  },
  {
    id: "monitoring",
    tab: "monitoring",
    badge: "Section 3 of 3",
    title: "Live Telemetry & Models",
    body: "Track real-time API predictions, error counts, last-100 cancel flag rates, P50/P95/P99 latencies, and active ML + LLM/embedding providers in one place.",
    tip: "Every request you make in the other tabs updates these live metrics automatically."
  }
];

const TAB_QUICK_HINTS = {
  predict: {
    title: "Order Simulator Tip",
    text: "Adjust sliders or click 'Monsoon Dinner' / 'High-Risk COD' to watch ETA & cancellation risk animate live."
  },
  support: {
    title: "Support Assistant Tip",
    text: "Ask in English or Hinglish (e.g. 'mera refund chahiye')—I support multi-turn follow-ups and guardrail traces."
  },
  monitoring: {
    title: "Telemetry Tip",
    text: "Inspect live request counts, latency percentiles, and active Groq + Gemini + sklearn model metadata."
  }
};

export function ZiaAvatarSvg({ speaking = false, size = 56 }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 80 80"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={`zia-svg ${speaking ? "is-speaking" : ""}`}
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="ziaHalo" x1="8" y1="8" x2="72" y2="72" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#ff5f6d" />
          <stop offset="100%" stopColor="#cb202d" />
        </linearGradient>
        <linearGradient id="ziaFace" x1="20" y1="18" x2="60" y2="62" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#fff8f8" />
          <stop offset="100%" stopColor="#ffe8eb" />
        </linearGradient>
      </defs>
      {/* Outer glowing ring */}
      <circle cx="40" cy="40" r="37" fill="url(#ziaHalo)" opacity="0.14" />
      <circle cx="40" cy="40" r="32" fill="url(#ziaHalo)" />
      {/* Headset / antenna */}
      <path
        d="M14 40C14 25.64 25.64 14 40 14C54.36 14 66 25.64 66 40"
        stroke="#ffffff"
        strokeWidth="3.2"
        strokeLinecap="round"
        opacity="0.9"
      />
      <rect x="10" y="34" width="6.5" height="14" rx="3.25" fill="#ffffff" />
      <rect x="63.5" y="34" width="6.5" height="14" rx="3.25" fill="#ffffff" />
      {/* Face visor */}
      <rect x="19" y="22" width="42" height="36" rx="18" fill="url(#ziaFace)" />
      <rect x="24" y="28" width="32" height="22" rx="11" fill="#1c1c1e" />
      {/* Animated eyes */}
      <circle cx="33.5" cy="38.5" r="3.1" fill="#ff7480" className="zia-eye" />
      <circle cx="46.5" cy="38.5" r="3.1" fill="#ff7480" className="zia-eye" />
      <circle cx="34.5" cy="37.4" r="1" fill="#ffffff" />
      <circle cx="47.5" cy="37.4" r="1" fill="#ffffff" />
      {/* Smile */}
      <path
        d="M35.5 44.5C37.2 46.7 42.8 46.7 44.5 44.5"
        stroke="#ffd1d6"
        strokeWidth="2.2"
        strokeLinecap="round"
        className="zia-mouth"
      />
      {/* Status spark */}
      <circle cx="62" cy="18" r="5" fill="#22c55e" stroke="#ffffff" strokeWidth="2" />
    </svg>
  );
}

export default function GuideAvatar({
  tourOpen,
  stepIndex,
  activeTab,
  onStartTour,
  onCloseTour,
  onStepChange,
  onSelectTab
}) {
  const step = TOUR_STEPS[stepIndex] || TOUR_STEPS[0];
  const isFirst = stepIndex === 0;
  const isLast = stepIndex === TOUR_STEPS.length - 1;
  const quickHint = TAB_QUICK_HINTS[activeTab] || TAB_QUICK_HINTS.predict;

  useEffect(() => {
    if (tourOpen && step.tab && step.tab !== activeTab) {
      onSelectTab(step.tab);
    }
  }, [tourOpen, step.tab, activeTab, onSelectTab]);

  useEffect(() => {
    if (!tourOpen) return undefined;
    const onKey = (e) => {
      if (e.key === "Escape") onCloseTour();
      if (e.key === "ArrowRight" && !isLast) onStepChange(stepIndex + 1);
      if (e.key === "ArrowLeft" && !isFirst) onStepChange(stepIndex - 1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [tourOpen, stepIndex, isFirst, isLast, onCloseTour, onStepChange]);

  return (
    <>
      {tourOpen && (
        <div className="tour-backdrop" role="dialog" aria-modal="true" aria-label="Interactive platform guide">
          <div className="tour-card">
            <div className="tour-top">
              <div className="tour-avatar-wrap">
                <div className="avatar-pulse-ring" />
                <ZiaAvatarSvg speaking size={66} />
              </div>
              <div className="tour-heading">
                <span className="tour-badge">{step.badge}</span>
                <h3>{step.title}</h3>
              </div>
              <button
                type="button"
                className="tour-close"
                onClick={onCloseTour}
                aria-label="Close guide"
                title="Skip tour"
              >
                &times;
              </button>
            </div>

            <p className="tour-body">{step.body}</p>

            <div className="tour-tip">
              <span className="tour-tip-dot" />
              <span>{step.tip}</span>
            </div>

            <div className="tour-sections-jump">
              {TOUR_STEPS.slice(1).map((item, idx) => {
                const targetIdx = idx + 1;
                const active = stepIndex === targetIdx;
                return (
                  <button
                    key={item.id}
                    type="button"
                    className={`tour-jump-pill ${active ? "is-current" : ""}`}
                    onClick={() => onStepChange(targetIdx)}
                  >
                    {item.tab === "predict"
                      ? "1. Simulator"
                      : item.tab === "support"
                        ? "2. Support AI"
                        : "3. Telemetry"}
                  </button>
                );
              })}
            </div>

            <div className="tour-footer">
              <div className="tour-dots" aria-hidden="true">
                {TOUR_STEPS.map((item, idx) => (
                  <button
                    key={item.id}
                    type="button"
                    className={`tour-dot ${idx === stepIndex ? "is-active" : ""}`}
                    onClick={() => onStepChange(idx)}
                    aria-label={`Go to step ${idx + 1}`}
                  />
                ))}
              </div>

              <div className="tour-actions">
                <button type="button" className="btn-ghost" onClick={onCloseTour}>
                  Skip
                </button>
                {!isFirst && (
                  <button
                    type="button"
                    className="btn-ghost"
                    onClick={() => onStepChange(stepIndex - 1)}
                  >
                    Back
                  </button>
                )}
                {isLast ? (
                  <button type="button" className="btn-zomato" onClick={onCloseTour}>
                    Start Exploring
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn-zomato"
                    onClick={() => onStepChange(stepIndex + 1)}
                  >
                    {isFirst ? "Show Me Around" : "Next Section"} &rarr;
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      {!tourOpen && (
        <div className="floating-guide-dock">
          <div className="floating-hint-card">
            <strong>{quickHint.title}</strong>
            <p>{quickHint.text}</p>
          </div>
          <button
            type="button"
            className="floating-avatar-btn"
            onClick={() => onStartTour(0)}
            title="Open Zia Interactive Guide"
          >
            <span className="avatar-pulse-ring subtle" />
            <ZiaAvatarSvg size={44} />
            <span className="floating-avatar-label">
              <strong>Zia Guide</strong>
              <span>Tour sections</span>
            </span>
          </button>
        </div>
      )}
    </>
  );
}
