import { useCallback, useEffect, useRef, useState } from "react";
import {
  Loader2, Sparkles, Cpu, BarChart2, Zap, TrendingUp, Rocket,
  CheckCircle2, AlertCircle, ArrowLeft, ArrowRight, ChevronDown, Info,
  ClipboardList, Upload, Download, Copy,
} from "lucide-react";
import { toast } from "sonner";
import Navbar from "@/components/landing/Navbar";
import UploadStep from "@/steps/UploadStep";
import * as api from "@/api/client";
import type {
  StatusResponse, ModelRec, ValidationResult, ClarificationQuestion, Metrics, TaskType,
  PreprocessStep, SanityCheckResult, SanityIssue,
} from "@/api/client";

const POLL_MS = 1500;

// Metric keys shown per task type — never mix regression & classification.
const TASK_KEYS: Record<string, string[]> = {
  regression: ["mae", "mse", "rmse", "r2", "mape"],
  classification: ["accuracy", "precision", "recall", "f1", "roc_auc"],
  forecasting: ["mae", "rmse", "mape", "r2"],
};
const METRIC_LABEL: Record<string, string> = {
  mae: "MAE", mse: "MSE", rmse: "RMSE", r2: "R²", mape: "MAPE",
  accuracy: "Accuracy", precision: "Precision", recall: "Recall", f1: "F1", roc_auc: "ROC-AUC",
  overfitting_detected: "Overfitting",
};

function metricKeysFor(taskType: TaskType | null | undefined, present: Set<string>): string[] {
  const base = TASK_KEYS[taskType ?? "regression"] ?? TASK_KEYS.regression;
  const shown = base.filter((k) => present.has(k));
  return shown.length ? shown : base;
}

function fmtMetric(v: number | boolean | null | undefined): string {
  if (v == null) return "—";
  if (typeof v === "boolean") return v ? "Yes" : "No";
  return Math.abs(v) >= 1000 ? v.toFixed(1) : v.toFixed(4);
}

function r2Class(key: string, v: number | boolean | null | undefined): string {
  if (key !== "r2" || typeof v !== "number") return "text-slate-600";
  if (v < 0) return "text-red-500 font-semibold";
  if (v < 0.5) return "text-amber-500 font-semibold";
  return "text-emerald-600 font-semibold";
}

function bestModel(validation: Record<string, ValidationResult>): string | null {
  let best: string | null = null;
  let bestScore = -Infinity;
  for (const [name, vr] of Object.entries(validation)) {
    const m = vr.metrics || {};
    const score = (m.r2 ?? m.f1 ?? m.accuracy ?? (m.mae != null ? -(m.mae as number) : undefined)) as number | undefined;
    if (typeof score === "number" && score > bestScore) { bestScore = score; best = name; }
  }
  return best ?? Object.keys(validation)[0] ?? null;
}

const STEPS = ["Upload", "Clarify", "Plan", "Preprocess", "Models", "Validate", "Check", "Improve", "Train", "Deploy"];
function stepIndex(s: StatusResponse | null): number {
  if (!s) return 0;
  if (s.awaiting === "clarify") return 1;
  if (s.awaiting === "plan_review") return 2;
  if (s.awaiting === "model_selection") return 4;
  if (s.awaiting === "validation_review") return 5;
  if (s.awaiting === "sanity_review") return 6;
  if (s.awaiting === "improvement_confirm") return 7;
  if (s.awaiting === "deploy") return 8;
  const byStage: Record<string, number> = {
    starting: 0, profiled: 1, clarified: 2, planned: 2, preprocessed: 3, recommended: 4,
    validated: 5, sanity_checked: 6, improved: 7, trained: 8, deployed: 9,
  };
  return byStage[s.stage] ?? 0;
}

// Previous decision point for the sequential Back button.
function backTarget(s: StatusResponse | null): string | null {
  if (!s) return null;
  if (s.awaiting === "plan_review") return "clarify";
  if (s.awaiting === "model_selection") return "planned";
  if (s.awaiting === "validation_review") return "model_selection";
  if (s.awaiting === "sanity_review") return null;  // no back from sanity — not yet at review
  if (s.awaiting === "improvement_confirm") return "review";
  if (s.awaiting === "deploy") return "review";
  if (!s.awaiting && s.stage === "deployed") return "review";
  return null;
}

// ─── progress bar ────────────────────────────────────────────────────────
function Progress({ current }: { current: number }) {
  return (
    <div className="flex items-start mb-10">
      {STEPS.map((label, idx) => {
        const done = idx < current;
        const active = idx === current;
        return (
          <div key={label} className="flex items-start flex-1 last:flex-none">
            <div className="flex flex-col items-center">
              <div className={[
                "w-8 h-8 rounded-full flex items-center justify-center text-xs font-bold transition-all duration-300",
                done ? "bg-pulse-500 text-white shadow-[0_2px_10px_rgba(249,115,22,0.35)]"
                  : active ? "bg-white border-2 border-pulse-500 text-pulse-600 shadow-sm"
                  : "bg-slate-100 border border-slate-200 text-slate-400",
              ].join(" ")}>
                {done ? <CheckCircle2 size={14} /> : idx + 1}
              </div>
              <span className={["text-[10px] font-semibold mt-1.5 tracking-wide", active ? "text-slate-900" : done ? "text-pulse-500" : "text-slate-400"].join(" ")}>{label}</span>
            </div>
            {idx < STEPS.length - 1 && (
              <div className={["flex-1 h-[2px] mt-4 mx-1.5 rounded transition-all duration-500", idx < current ? "bg-pulse-500/50" : "bg-slate-200"].join(" ")} />
            )}
          </div>
        );
      })}
    </div>
  );
}

// ─── metrics table (task-filtered) ────────────────────────────────────────
function MetricsTable({ validation, taskType, highlight }: {
  validation: Record<string, ValidationResult>; taskType: TaskType | null | undefined; highlight?: string | null;
}) {
  const entries = Object.entries(validation);
  const present = new Set<string>();
  entries.forEach(([, v]) => Object.entries(v.metrics || {}).forEach(([k, val]) => { if (val != null) present.add(k); }));
  const keys = metricKeysFor(taskType, present);
  if (!entries.length) return null;
  return (
    <div className="rounded-2xl border border-slate-200 overflow-hidden bg-white">
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="bg-slate-50/80 border-b border-slate-200">
              <th className="text-left px-4 py-3 text-[11px] font-semibold text-slate-400 uppercase tracking-wider">Model</th>
              {keys.map((k) => <th key={k} className="text-right px-4 py-3 text-[11px] font-semibold text-slate-400 uppercase tracking-wider">{METRIC_LABEL[k] ?? k}</th>)}
            </tr>
          </thead>
          <tbody>
            {entries.map(([model, v]) => (
              <tr key={model} className={["border-b last:border-0 border-slate-100", model === highlight ? "bg-pulse-500/[0.05]" : ""].join(" ")}>
                <td className="px-4 py-3 font-medium text-slate-800 whitespace-nowrap">
                  {model === highlight && <TrendingUp size={12} className="inline mr-1.5 text-pulse-500" />}{model}
                </td>
                {keys.map((k) => <td key={k} className={["px-4 py-3 text-right font-mono text-[13px]", r2Class(k, (v.metrics || {})[k])].join(" ")}>{fmtMetric((v.metrics || {})[k])}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

// ─── panel scaffold ───────────────────────────────────────────────────────
function Panel({ chip, title, accent, subtitle, children }: {
  chip: string; title: string; accent: string; subtitle?: string; children: React.ReactNode;
}) {
  return (
    <div className="pipeline-enter w-full space-y-6">
      <div>
        <div className="step-chip mb-4"><Sparkles size={11} />{chip}</div>
        <h2 className="text-3xl sm:text-4xl font-display font-bold text-slate-900 leading-[1.1] tracking-tight">
          {title} <span className="bg-gradient-to-r from-pulse-500 to-orange-500 bg-clip-text text-transparent">{accent}</span>
        </h2>
        {subtitle && <p className="mt-3 text-slate-500 text-[15px] leading-relaxed max-w-xl">{subtitle}</p>}
      </div>
      {children}
    </div>
  );
}

function PrimaryBtn({ onClick, disabled, busy, icon, children, className = "" }: {
  onClick: () => void; disabled?: boolean; busy?: boolean; icon: React.ReactNode; children: React.ReactNode; className?: string;
}) {
  return (
    <button onClick={onClick} disabled={disabled}
      className={["inline-flex items-center justify-center gap-2 px-6 py-3.5 rounded-xl font-semibold text-white text-[15px] transition-all",
        "bg-gradient-to-r from-pulse-500 to-orange-500 shadow-[0_4px_16px_rgba(249,115,22,0.3)] hover:shadow-[0_6px_22px_rgba(249,115,22,0.42)] hover:-translate-y-px",
        "disabled:opacity-50 disabled:cursor-not-allowed disabled:translate-y-0 disabled:shadow-none", className].join(" ")}>
      {busy ? <Loader2 size={18} className="animate-spin" /> : icon}{children}
    </button>
  );
}

function GhostBtn({ onClick, disabled, icon, children, tone = "slate" }: {
  onClick: () => void; disabled?: boolean; icon?: React.ReactNode; children: React.ReactNode; tone?: "slate" | "purple";
}) {
  const c = tone === "purple" ? "border-purple-200 text-purple-600 hover:bg-purple-50" : "border-slate-200 text-slate-600 hover:bg-slate-50";
  return (
    <button onClick={onClick} disabled={disabled}
      className={["inline-flex items-center justify-center gap-2 px-5 py-3.5 rounded-xl border font-medium text-sm transition-colors disabled:opacity-50", c].join(" ")}>
      {icon}{children}
    </button>
  );
}

// ─── main controller ───────────────────────────────────────────────────────
export default function PipelineView() {
  const [jobId, setJobId] = useState<string | null>(null);
  const [status, setStatus] = useState<StatusResponse | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const seenJob = useRef<string | null>(null);

  useEffect(() => {
    if (!jobId) return;
    let active = true;
    const tick = async () => { try { const s = await api.getStatus(jobId); if (active) setStatus(s); } catch { /* */ } };
    tick();
    const id = window.setInterval(tick, POLL_MS);
    return () => { active = false; window.clearInterval(id); };
  }, [jobId]);

  const refresh = useCallback(async () => { if (jobId) { try { setStatus(await api.getStatus(jobId)); } catch { /* */ } } }, [jobId]);

  const onUploaded = useCallback(async (id: string) => {
    if (seenJob.current === id) return;
    seenJob.current = id;
    setJobId(id);
    try { await api.startPipeline(id); } catch (e) { toast.error(String(e)); }
  }, []);

  const act = useCallback(async (fn: () => Promise<unknown>, msg?: string) => {
    setSubmitting(true);
    try { await fn(); if (msg) toast.success(msg); await refresh(); }
    catch (e) { toast.error(e instanceof Error ? e.message : "Action failed"); }
    finally { setSubmitting(false); }
  }, [refresh]);

  if (!jobId) {
    return <Shell><UploadStep onSuccess={(id) => onUploaded(id)} /></Shell>;
  }

  const s = status;
  const busy = s?.busy || submitting;
  const awaiting = s?.awaiting ?? null;
  const back = backTarget(s);

  const onBack = () => {
    if (!jobId || !back) return;
    if (!window.confirm("Going back will discard the progress after this step. Continue?")) return;
    act(() => api.rewindToStage(jobId, back), "Went back a step");
  };

  return (
    <Shell>
      <Progress current={stepIndex(s)} />

      {back && !busy && (
        <button onClick={onBack} className="inline-flex items-center gap-1.5 text-sm text-slate-500 hover:text-slate-800 transition-colors mb-6">
          <ArrowLeft size={15} /> Back a step <span className="text-slate-400">(discards later progress)</span>
        </button>
      )}

      {s?.error && (
        <div className="flex items-start gap-3 px-4 py-3 rounded-xl bg-red-50 border border-red-200 text-red-600 text-sm mb-5">
          <AlertCircle size={15} className="mt-0.5 flex-shrink-0" /><span>{s.error}</span>
        </div>
      )}

      {awaiting === "clarify" && s?.pending?.questions && (
        <ClarifyPanel questions={s.pending.questions} busy={busy}
          onSubmit={(answers) => act(() => api.submitClarification(jobId, answers), "Answers submitted")} />
      )}

      {awaiting === "plan_review" && (
        <PlanReviewPanel
          steps={s?.pending?.plan?.preprocessing_steps ?? []}
          busy={busy}
          onApprove={() => act(() => api.submitPlanReview(jobId, true), "Plan approved")}
          onFeedback={(fb) => act(() => api.submitPlanReview(jobId, false, fb), "Feedback submitted — regenerating plan…")}
        />
      )}

      {awaiting === "model_selection" && (
        <SelectPanel recs={s?.pending?.recommendations ?? s?.recommendations ?? []} busy={busy}
          onSubmit={(models) => act(() => api.submitSelection(jobId, models))} />
      )}

      {awaiting === "sanity_review" && s?.pending?.sanity && (
        <SanityReviewPanel
          sanity={s.pending.sanity}
          busy={busy}
          onContinue={() => act(() => api.submitSanityReview(jobId, false), "Continuing with current results…")}
          onFix={() => act(() => api.submitSanityReview(jobId, true), "Fixing issues — regenerating preprocessing plan…")}
        />
      )}

      {awaiting === "validation_review" && s?.validation && (
        <ReviewPanel validation={s.validation} taskType={s.task_type} busy={busy}
          onTrain={(m) => act(() => api.submitReview(jobId, "train", m))}
          onImprove={(m) => act(() => api.submitReview(jobId, "improve", m))}
          onReRecommend={() => act(() => api.submitReview(jobId, "rerecommend"))} />
      )}

      {awaiting === "improvement_confirm" && s?.improvement && (
        <ImprovePanel improvement={s.improvement} taskType={s.task_type} busy={busy}
          onAccept={() => act(() => api.submitImprovementDecision(jobId, true), "Improved model accepted")}
          onReject={() => act(() => api.submitImprovementDecision(jobId, false))} />
      )}

      {awaiting === "deploy" && (
        <DeployPanel busy={busy}
          onDeploy={() => act(() => api.submitDeploy(jobId, true), "Deployed")}
          onStop={() => act(() => api.submitDeploy(jobId, false))} />
      )}

      {!awaiting && s?.stage === "deployed" && <DeploymentPanel jobId={jobId} chosen={s.chosen_model ?? null} />}

      {!awaiting && busy && s?.stage !== "deployed" && <Working stage={s?.stage ?? "starting"} />}
    </Shell>
  );
}

// ─── working state ─────────────────────────────────────────────────────────
const STAGE_BLURB: Record<string, string> = {
  starting: "Spinning up the pipeline…",
  profiled: "Analysing your dataset…",
  clarified: "Designing the preprocessing plan…",
  planned: "Executing the approved preprocessing steps…",
  preprocessed: "Recommending the best models…",
  recommended: "Validating the selected models…",
  validated: "Running quality checks on validation metrics…",
  sanity_checked: "Quality check complete — awaiting your decision…",
  improved: "Preparing training…",
  trained: "Finalising the model…",
};
function Working({ stage }: { stage: string }) {
  return (
    <div className="flex flex-col items-center justify-center gap-4 py-16">
      <div className="relative w-12 h-12">
        <div className="absolute inset-0 rounded-full border-2 border-slate-200" />
        <div className="absolute inset-0 rounded-full border-2 border-pulse-500 border-t-transparent animate-spin" />
      </div>
      <div className="text-center">
        <p className="text-base font-semibold text-slate-800 capitalize">{stage.replace(/_/g, " ")}</p>
        <p className="text-sm text-slate-400 mt-1">{STAGE_BLURB[stage] ?? "Agents are thinking and running code…"}</p>
      </div>
    </div>
  );
}

// ─── clarify ──────────────────────────────────────────────────────────────
function ClarifyPanel({ questions, busy, onSubmit }: {
  questions: ClarificationQuestion[]; busy: boolean; onSubmit: (a: Record<string, string>) => void;
}) {
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const set = (q: string, a: string) => setAnswers((p) => ({ ...p, [q]: a }));
  return (
    <Panel chip="Step · Clarify" title="A few quick" accent="questions"
      subtitle="Your answers help the AI choose better preprocessing and models for your data.">
      <div className="space-y-4">
        {questions.map((q) => (
          <div key={q.question} className="rounded-2xl border border-slate-200 bg-white p-5">
            <p className="text-[11px] font-semibold text-pulse-500 uppercase tracking-wider">{q.header}</p>
            <p className="text-[15px] font-medium text-slate-800 mt-1.5">{q.question}</p>
            <div className="flex flex-wrap gap-2 mt-3.5">
              {q.options.map((opt) => (
                <button key={opt} type="button" disabled={busy} onClick={() => set(q.question, opt)}
                  className={["px-3.5 py-1.5 rounded-full text-[13px] font-medium border transition-all",
                    answers[q.question] === opt ? "bg-pulse-500 text-white border-pulse-500 shadow-sm" : "bg-white text-slate-600 border-slate-200 hover:border-pulse-300"].join(" ")}>
                  {opt}
                </button>
              ))}
            </div>
            {q.allow_free_text && (
              <input className="pipeline-input mt-3" placeholder="Or type your own answer…"
                value={q.options.includes(answers[q.question]) ? "" : (answers[q.question] ?? "")}
                onChange={(e) => set(q.question, e.target.value)} />
            )}
          </div>
        ))}
      </div>
      <PrimaryBtn className="w-full" onClick={() => onSubmit(answers)} disabled={busy} busy={busy} icon={<ArrowRight size={18} />}>Continue</PrimaryBtn>
    </Panel>
  );
}

// ─── preprocessing plan review ────────────────────────────────────────────────
function PlanReviewPanel({ steps, busy, onApprove, onFeedback }: {
  steps: PreprocessStep[];
  busy: boolean;
  onApprove: () => void;
  onFeedback: (feedback: string) => void;
}) {
  const [showFeedback, setShowFeedback] = useState(false);
  const [feedback, setFeedback] = useState("");

  const handleFeedbackSubmit = () => {
    if (!feedback.trim()) return;
    onFeedback(feedback.trim());
    setFeedback("");
    setShowFeedback(false);
  };

  return (
    <Panel chip="Step · Preprocessing Plan" title="Review the" accent="data plan"
      subtitle="The AI has designed these steps to clean and prepare your dataset. Approve to proceed, or tell us what to change.">

      {steps.length === 0 ? (
        <div className="flex items-center gap-2 text-slate-400 py-4">
          <Loader2 size={16} className="animate-spin" /> Loading plan…
        </div>
      ) : (
        <div className="space-y-2.5">
          {steps.map((s, i) => (
            <div key={s.step} className="rounded-2xl border border-slate-200 bg-white p-4 flex gap-4">
              <div className="shrink-0 w-8 h-8 rounded-full bg-pulse-100 flex items-center justify-center text-xs font-bold text-pulse-600">
                {i + 1}
              </div>
              <div className="flex-1 min-w-0">
                <p className="text-[14px] font-semibold text-slate-800">{s.action}</p>
                {s.columns.length > 0 && s.columns[0] !== "all" && (
                  <div className="flex flex-wrap gap-1.5 mt-1.5">
                    {s.columns.map((col) => (
                      <span key={col} className="px-2 py-0.5 rounded-full bg-slate-100 text-slate-500 text-[11px] font-medium border border-slate-200">
                        {col}
                      </span>
                    ))}
                  </div>
                )}
                {s.columns[0] === "all" && (
                  <span className="text-[11px] text-slate-400 mt-1 block">Applies to all columns</span>
                )}
                <p className="mt-1.5 text-[13px] text-slate-500 leading-relaxed">{s.reason}</p>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Feedback input */}
      {showFeedback && (
        <div className="rounded-2xl border border-amber-200 bg-amber-50/50 p-4 space-y-3">
          <p className="text-[13px] font-medium text-amber-800">
            Describe what to change (e.g. "don't drop the customer_id column" or "use label encoding instead of one-hot"):
          </p>
          <textarea
            className="w-full rounded-xl border border-slate-200 bg-white px-4 py-3 text-[14px] text-slate-800 placeholder:text-slate-400 resize-none focus:outline-none focus:ring-2 focus:ring-pulse-400"
            rows={3}
            placeholder="Type your feedback here…"
            value={feedback}
            onChange={(e) => setFeedback(e.target.value)}
            disabled={busy}
          />
          <div className="flex gap-2">
            <PrimaryBtn
              className="flex-1"
              onClick={handleFeedbackSubmit}
              disabled={busy || !feedback.trim()}
              busy={busy}
              icon={<ArrowRight size={16} />}
            >
              Regenerate plan
            </PrimaryBtn>
            <GhostBtn onClick={() => setShowFeedback(false)} disabled={busy}>Cancel</GhostBtn>
          </div>
        </div>
      )}

      {!showFeedback && (
        <div className="flex flex-wrap gap-2.5">
          <PrimaryBtn
            className="flex-1 min-w-[180px]"
            onClick={onApprove}
            disabled={busy || steps.length === 0}
            busy={busy}
            icon={<CheckCircle2 size={18} />}
          >
            Approve &amp; preprocess
          </PrimaryBtn>
          <GhostBtn
            onClick={() => setShowFeedback(true)}
            disabled={busy}
            icon={<ClipboardList size={15} />}
          >
            Request changes
          </GhostBtn>
        </div>
      )}
    </Panel>
  );
}

// ─── model selection (with expandable layman reasoning) ─────────────────────
function SelectPanel({ recs, busy, onSubmit }: { recs: ModelRec[]; busy: boolean; onSubmit: (m: string[]) => void }) {
  const [picked, setPicked] = useState<string[]>(recs.map((r) => r.name));
  const [openWhy, setOpenWhy] = useState<string | null>(null);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { setPicked(recs.map((r) => r.name)); }, [recs.map((r) => r.name).join("|")]);
  const toggle = (name: string) => setPicked((p) => p.includes(name) ? p.filter((x) => x !== name) : [...p, name]);
  return (
    <Panel chip="Step · Model Selection" title="Choose your" accent="models"
      subtitle="These models suit your data best. Pick which ones to validate — expand “Why this model?” for a plain-English explanation.">
      <div className="space-y-3">
        {recs.map((r) => {
          const open = openWhy === r.name;
          const on = picked.includes(r.name);
          return (
            <div key={r.name} className={["rounded-2xl border transition-all", on ? "border-pulse-500/40 bg-pulse-500/[0.03] shadow-sm" : "border-slate-200 bg-white"].join(" ")}>
              <label className="flex items-center gap-3.5 p-4 cursor-pointer">
                <input type="checkbox" className="w-4 h-4 accent-pulse-500" checked={on} disabled={busy} onChange={() => toggle(r.name)} />
                <div className="flex-1 min-w-0">
                  <p className="text-[15px] font-semibold text-slate-900 flex items-center gap-2"><Cpu size={14} className="text-pulse-500" />{r.name}</p>
                </div>
                <button type="button" onClick={(e) => { e.preventDefault(); setOpenWhy(open ? null : r.name); }}
                  className="inline-flex items-center gap-1 text-xs font-medium text-slate-500 hover:text-pulse-600 transition-colors">
                  <Info size={13} /> Why this model?
                  <ChevronDown size={13} className={["transition-transform", open ? "rotate-180" : ""].join(" ")} />
                </button>
              </label>
              {open && (
                <div className="px-4 pb-4 pt-0 ml-[30px]">
                  <div className="rounded-xl bg-slate-50 border border-slate-100 p-3.5 text-[13.5px] text-slate-600 leading-relaxed">{r.reason}</div>
                </div>
              )}
            </div>
          );
        })}
      </div>
      <PrimaryBtn className="w-full" onClick={() => onSubmit(picked)} disabled={busy || picked.length === 0} busy={busy} icon={<BarChart2 size={18} />}>
        Validate {picked.length} model{picked.length === 1 ? "" : "s"}
      </PrimaryBtn>
    </Panel>
  );
}

// ─── validation review ──────────────────────────────────────────────────────
function ReviewPanel({ validation, taskType, busy, onTrain, onImprove, onReRecommend }: {
  validation: Record<string, ValidationResult>; taskType: TaskType | null | undefined; busy: boolean;
  onTrain: (m: string) => void; onImprove: (m: string) => void; onReRecommend: () => void;
}) {
  const best = bestModel(validation);
  const [model, setModel] = useState<string>(best ?? "");
  useEffect(() => { if (best) setModel(best); }, [best]);
  return (
    <Panel chip="Step · Validation Review" title="Pick the" accent="winner"
      subtitle="Review how each model performed on held-out data, then train it or improve it first.">
      <MetricsTable validation={validation} taskType={taskType} highlight={best} />
      <div className="flex items-center gap-2.5">
        <span className="text-sm text-slate-500">Model:</span>
        <select className="border border-slate-200 rounded-xl px-3 py-2 bg-white text-sm font-medium" value={model} disabled={busy} onChange={(e) => setModel(e.target.value)}>
          {Object.keys(validation).map((m) => <option key={m} value={m}>{m}</option>)}
        </select>
      </div>
      <div className="flex flex-wrap gap-2.5">
        <PrimaryBtn className="flex-1 min-w-[160px]" onClick={() => onTrain(model)} disabled={busy || !model} busy={busy} icon={<TrendingUp size={18} />}>Train this model</PrimaryBtn>
        <GhostBtn tone="purple" onClick={() => onImprove(model)} disabled={busy || !model} icon={<Zap size={16} />}>Improve first</GhostBtn>
        <GhostBtn onClick={onReRecommend} disabled={busy}>Re-recommend</GhostBtn>
      </div>
    </Panel>
  );
}

// ─── improvement review ─────────────────────────────────────────────────────
function ImprovePanel({ improvement, taskType, busy, onAccept, onReject }: {
  improvement: NonNullable<StatusResponse["improvement"]>; taskType: TaskType | null | undefined; busy: boolean;
  onAccept: () => void; onReject: () => void;
}) {
  const present = new Set<string>();
  [improvement.baseline_metrics, improvement.improved_metrics].forEach((mm) =>
    Object.entries(mm || {}).forEach(([k, v]) => { if (v != null) present.add(k); }));
  const keys = metricKeysFor(taskType, present);
  const delta = (k: string) => {
    const b = (improvement.baseline_metrics as Metrics)[k];
    const a = (improvement.improved_metrics as Metrics)[k];
    if (typeof b !== "number" || typeof a !== "number") return null;
    const higherBetter = ["r2", "accuracy", "precision", "recall", "f1", "roc_auc"].includes(k);
    const better = higherBetter ? a > b : a < b;
    const same = Math.abs(a - b) < 1e-9;
    return same ? null : better;
  };
  return (
    <Panel chip="Step · Improvement" title="Review the" accent="improvement"
      subtitle={improvement.skipped_already_good ? "The baseline was already strong, so no changes were made." : "Before vs. after the improvement pass."}>
      <div className="rounded-2xl border border-slate-200 overflow-hidden bg-white">
        <table className="w-full text-sm">
          <thead><tr className="bg-slate-50/80 border-b border-slate-200">
            <th className="text-left px-4 py-3 text-[11px] font-semibold text-slate-400 uppercase tracking-wider">Metric</th>
            <th className="text-right px-4 py-3 text-[11px] font-semibold text-slate-400 uppercase tracking-wider">Before</th>
            <th className="text-right px-4 py-3 text-[11px] font-semibold text-slate-400 uppercase tracking-wider">After</th>
          </tr></thead>
          <tbody>
            {keys.map((k) => {
              const d = delta(k);
              return (
                <tr key={k} className="border-b last:border-0 border-slate-100">
                  <td className="px-4 py-3 font-medium text-slate-700">{METRIC_LABEL[k] ?? k}</td>
                  <td className="px-4 py-3 text-right font-mono text-[13px] text-slate-400">{fmtMetric((improvement.baseline_metrics as Metrics)[k])}</td>
                  <td className={["px-4 py-3 text-right font-mono text-[13px]", d === true ? "text-emerald-600 font-semibold" : d === false ? "text-red-500" : "text-slate-700"].join(" ")}>
                    {fmtMetric((improvement.improved_metrics as Metrics)[k])}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {improvement.steps && (
        <details className="text-sm text-slate-500 group">
          <summary className="cursor-pointer font-medium inline-flex items-center gap-1.5 hover:text-slate-700">
            <ChevronDown size={14} className="transition-transform group-open:rotate-180" /> What the AI tried
          </summary>
          <pre className="mt-2.5 whitespace-pre-wrap bg-slate-50 border border-slate-200 rounded-xl p-4 text-[13px] leading-relaxed">{improvement.steps}</pre>
        </details>
      )}
      <div className="flex flex-wrap gap-2.5">
        <PrimaryBtn className="flex-1 min-w-[200px]" onClick={onAccept} disabled={busy} busy={busy} icon={<CheckCircle2 size={18} />}>Accept &amp; train improved</PrimaryBtn>
        <GhostBtn onClick={onReject} disabled={busy}>Reject &amp; train baseline</GhostBtn>
      </div>
    </Panel>
  );
}

// ─── deploy gate ─────────────────────────────────────────────────────────────
function DeployPanel({ busy, onDeploy, onStop }: { busy: boolean; onDeploy: () => void; onStop: () => void }) {
  return (
    <Panel chip="Step · Deployment" title="Ready to" accent="deploy?"
      subtitle="Your model is trained. Deploy it to enable the live prediction API.">
      <div className="flex flex-wrap gap-2.5">
        <PrimaryBtn className="flex-1 min-w-[160px]" onClick={onDeploy} disabled={busy} busy={busy} icon={<Rocket size={18} />}>Deploy model</PrimaryBtn>
        <GhostBtn onClick={onStop} disabled={busy}>Not yet</GhostBtn>
      </div>
    </Panel>
  );
}

// ─── deployed → predict ──────────────────────────────────────────────────────
function DeploymentPanel({ jobId, chosen }: { jobId: string; chosen: string | null }) {
  const [feats, setFeats] = useState<string[]>([]);
  const [target, setTarget] = useState<string | null>(null);
  const [values, setValues] = useState<Record<string, string>>({});
  const [result, setResult] = useState<number | string | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  // Batch predict state
  const [batchFile, setBatchFile] = useState<File | null>(null);
  const [batchLoading, setBatchLoading] = useState(false);
  const [batchErr, setBatchErr] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const endpointUrl = `${api.API_BASE}/api/predict/${jobId}`;

  useEffect(() => {
    api.getFeatures(jobId).then((f) => { setFeats(f.raw_features); setTarget(f.target_column); }).catch((e) => setErr(String(e)));
  }, [jobId]);

  const onPredict = async () => {
    setLoading(true); setErr(null); setResult(null);
    try { const r = await api.predict(jobId, values, true); setResult(r.prediction); }
    catch (e) { setErr(e instanceof Error ? e.message : "Prediction failed"); }
    finally { setLoading(false); }
  };

  const onBatchPredict = async () => {
    if (!batchFile) return;
    setBatchLoading(true); setBatchErr(null);
    try {
      const blob = await api.predictBatch(jobId, batchFile);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${batchFile.name.replace(/\.csv$/i, "")}_predictions.csv`;
      a.click();
      URL.revokeObjectURL(url);
      toast.success("Predictions downloaded!");
    } catch (e) {
      setBatchErr(e instanceof Error ? e.message : "Batch prediction failed");
    } finally {
      setBatchLoading(false);
    }
  };

  const copyEndpoint = () => {
    navigator.clipboard.writeText(endpointUrl).then(() => toast.success("Endpoint URL copied"));
  };

  return (
    <Panel chip="Deployed" title="Your model is" accent="live"
      subtitle={`Model: ${chosen ?? "trained model"}. Use the live form, upload a CSV for batch predictions, or call the API directly.`}>

      {/* Endpoint URL */}
      <div>
        <p className="text-[11px] font-semibold uppercase tracking-widest text-slate-400 mb-2">Prediction Endpoint</p>
        <div className="flex items-center gap-2 rounded-xl border border-slate-200 bg-slate-50 px-4 py-2.5">
          <span className="text-xs font-bold text-orange-500 shrink-0">POST</span>
          <code className="flex-1 text-[12px] text-slate-700 font-mono truncate">{endpointUrl}</code>
          <button onClick={copyEndpoint} className="shrink-0 text-slate-400 hover:text-pulse-600 transition-colors">
            <Copy size={14} />
          </button>
        </div>
        <p className="mt-1.5 text-[11px] text-slate-400">
          Body: <code className="font-mono bg-slate-100 px-1 rounded">{"{ \"features\": {...}, \"raw\": true }"}</code>
        </p>
      </div>

      {/* Live single prediction */}
      <div>
        <p className="text-[11px] font-semibold uppercase tracking-widest text-slate-400 mb-3">Live Prediction</p>
        {err && <div className="px-4 py-2.5 rounded-xl bg-red-50 border border-red-200 text-red-600 text-sm mb-3">{err}</div>}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
          {feats.map((f) => (
            <div key={f}>
              <label className="block text-xs font-semibold text-slate-500 mb-1.5">{f}</label>
              <input className="pipeline-input" value={values[f] ?? ""} onChange={(e) => setValues((p) => ({ ...p, [f]: e.target.value }))} placeholder={`Enter ${f}`} />
            </div>
          ))}
        </div>
        <div className="mt-4">
          <PrimaryBtn className="w-full" onClick={onPredict} disabled={loading || feats.length === 0} busy={loading} icon={<Rocket size={18} />}>Predict</PrimaryBtn>
        </div>
        {result != null && (
          <div className="rounded-2xl border border-emerald-200 bg-gradient-to-br from-emerald-50 to-white px-5 py-4 mt-4">
            <p className="text-[11px] font-semibold text-emerald-500 uppercase tracking-wider">Predicted {target ?? "value"}</p>
            <p className="text-3xl font-bold text-emerald-700 mt-1.5">{typeof result === "number" ? result.toLocaleString(undefined, { maximumFractionDigits: 2 }) : result}</p>
          </div>
        )}
      </div>

      {/* Batch CSV prediction */}
      <div>
        <p className="text-[11px] font-semibold uppercase tracking-widest text-slate-400 mb-3">Batch Predictions (CSV)</p>
        <p className="text-[13px] text-slate-500 mb-3">
          Upload a CSV with the same columns as your training data (without the target column). IntelliModel will add a <code className="font-mono bg-slate-100 px-1 rounded text-[12px]">prediction</code> column and return the file.
        </p>
        {batchErr && <div className="px-4 py-2.5 rounded-xl bg-red-50 border border-red-200 text-red-600 text-sm mb-3">{batchErr}</div>}
        <div
          className="rounded-2xl border-2 border-dashed border-slate-200 bg-slate-50/50 p-6 text-center cursor-pointer hover:border-pulse-300 hover:bg-pulse-50/30 transition-colors"
          onClick={() => fileInputRef.current?.click()}
        >
          <Upload size={20} className="mx-auto text-slate-400 mb-2" />
          {batchFile ? (
            <p className="text-sm font-medium text-slate-700">{batchFile.name}</p>
          ) : (
            <p className="text-sm text-slate-400">Click to select a CSV file</p>
          )}
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv"
            className="hidden"
            onChange={(e) => setBatchFile(e.target.files?.[0] ?? null)}
          />
        </div>
        <div className="mt-3">
          <PrimaryBtn
            className="w-full"
            onClick={onBatchPredict}
            disabled={batchLoading || !batchFile}
            busy={batchLoading}
            icon={<Download size={18} />}
          >
            Run batch &amp; download
          </PrimaryBtn>
        </div>
      </div>
    </Panel>
  );
}

// ─── sanity review ───────────────────────────────────────────────────────────
const SEV_STYLE: Record<string, string> = {
  high:   "bg-red-50 border-red-200 text-red-800",
  medium: "bg-amber-50 border-amber-200 text-amber-800",
  low:    "bg-yellow-50 border-yellow-200 text-yellow-700",
};
const SEV_DOT: Record<string, string> = {
  high: "bg-red-500", medium: "bg-amber-500", low: "bg-yellow-400",
};

function SanityIssueCard({ issue }: { issue: SanityIssue }) {
  const [open, setOpen] = useState(false);
  const style = SEV_STYLE[issue.severity] ?? SEV_STYLE.medium;
  return (
    <div className={`rounded-xl border p-4 ${style}`}>
      <button
        onClick={() => setOpen((o) => !o)}
        className="w-full flex items-start gap-3 text-left"
      >
        <span className={`mt-1.5 w-2 h-2 rounded-full shrink-0 ${SEV_DOT[issue.severity]}`} />
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-[11px] font-bold uppercase tracking-wider opacity-60">
              {issue.severity}
            </span>
            <span className="text-[13px] font-semibold">
              {issue.category.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase())}
            </span>
          </div>
          <p className="mt-1 text-[13px] leading-relaxed">{issue.description}</p>
        </div>
        <ChevronDown size={14} className={`shrink-0 mt-1 transition-transform ${open ? "rotate-180" : ""}`} />
      </button>

      {open && (
        <div className="mt-3 ml-5 space-y-2 text-[12px]">
          <div>
            <span className="font-semibold uppercase tracking-wide opacity-60">Evidence</span>
            <p className="mt-0.5 leading-relaxed">{issue.evidence}</p>
          </div>
          <div>
            <span className="font-semibold uppercase tracking-wide opacity-60">Suggested fix</span>
            <p className="mt-0.5 leading-relaxed">{issue.suggested_fix}</p>
          </div>
        </div>
      )}
    </div>
  );
}

function SanityReviewPanel({ sanity, busy, onContinue, onFix }: {
  sanity: SanityCheckResult;
  busy: boolean;
  onContinue: () => void;
  onFix: () => void;
}) {
  const overallStyle = SEV_STYLE[sanity.overall_severity] ?? SEV_STYLE.medium;

  return (
    <Panel
      chip="Step · Quality Check"
      title="Potential issues"
      accent="detected"
      subtitle="IntelliModel reviewed the validation metrics and code. See what was found before proceeding."
    >
      {/* Summary banner */}
      <div className={`rounded-xl border px-4 py-3 text-[13px] leading-relaxed ${overallStyle}`}>
        <AlertCircle size={14} className="inline mr-2 mb-0.5 shrink-0" />
        {sanity.summary}
      </div>

      {/* Issue cards */}
      <div className="space-y-2.5">
        {sanity.issues.map((issue, i) => (
          <SanityIssueCard key={i} issue={issue} />
        ))}
      </div>

      {/* Actions */}
      <div className="flex flex-col sm:flex-row gap-3 pt-2">
        <PrimaryBtn
          onClick={onFix}
          disabled={busy}
          busy={busy}
          icon={<Zap size={17} />}
          className="flex-1"
        >
          Fix Issues &amp; Retrain
        </PrimaryBtn>
        <GhostBtn onClick={onContinue} disabled={busy} icon={<ArrowRight size={15} />}>
          Continue anyway
        </GhostBtn>
      </div>
      <p className="text-[11px] text-slate-400 text-center">
        "Fix Issues" regenerates the preprocessing plan with targeted corrections, then re-runs validation.
      </p>
    </Panel>
  );
}


// ─── shell ────────────────────────────────────────────────────────────────
function Shell({ children }: { children: React.ReactNode }) {
  return (
    <div className="relative min-h-screen bg-slate-50 overflow-x-hidden">
      <div aria-hidden className="pointer-events-none fixed top-0 right-0 w-[600px] h-[600px] opacity-[0.18] z-0"
        style={{ background: "radial-gradient(ellipse at top right, rgba(249,115,22,0.5) 0%, transparent 65%)" }} />
      <div aria-hidden className="pointer-events-none fixed inset-0 z-0"
        style={{ backgroundImage: "radial-gradient(rgba(0,0,0,0.035) 1px, transparent 1px)", backgroundSize: "32px 32px" }} />
      <Navbar />
      <main className="relative z-10 px-4 sm:px-6 pt-28 pb-24">
        <div className="max-w-3xl mx-auto">
          <div className="rounded-3xl bg-white border border-slate-200/80 shadow-[0_8px_40px_rgba(15,23,42,0.06)] p-8 sm:p-12">{children}</div>
        </div>
      </main>
    </div>
  );
}
