import { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  Loader2, ChevronRight, Activity, Clock, Database, Target,
  BarChart3, AlertCircle, CheckCircle2, Cpu, ArrowRight,
  RefreshCw, Upload, X, TrendingUp, TrendingDown, Minus,
} from "lucide-react";
import {
  getHistory, retrainModel, getRetrainStatus,
  type HistoryJob, type TaskType, type RetrainStatusResponse,
} from "@/api/client";
import Navbar from "@/components/landing/Navbar";

// ── helpers ──────────────────────────────────────────────────────────────────
function stageBadge(stage: string, busy?: boolean) {
  if (busy) return { label: "Running…", color: "bg-blue-100 text-blue-700 border-blue-200" };
  switch (stage) {
    case "deployed":  return { label: "Deployed",   color: "bg-green-100 text-green-700 border-green-200" };
    case "trained":   return { label: "Trained",    color: "bg-emerald-100 text-emerald-700 border-emerald-200" };
    case "validated": return { label: "Validated",  color: "bg-purple-100 text-purple-700 border-purple-200" };
    case "improved":  return { label: "Improved",   color: "bg-indigo-100 text-indigo-700 border-indigo-200" };
    case "error":     return { label: "Error",      color: "bg-red-100 text-red-700 border-red-200" };
    case "uploaded":  return { label: "Uploaded",   color: "bg-gray-100 text-gray-600 border-gray-200" };
    default:          return { label: stage,        color: "bg-gray-100 text-gray-600 border-gray-200" };
  }
}

function primaryMetric(
  metrics: Record<string, number | boolean | null> | null,
  taskType: TaskType | null,
) {
  if (!metrics) return null;
  const key =
    taskType === "classification" ? "f1" :
    taskType === "forecasting"    ? "mae" :
    "r2";
  const val = metrics[key];
  if (val === null || val === undefined || typeof val === "boolean") return null;
  const pct = ["r2", "f1", "accuracy", "roc_auc"].includes(key);
  return { key: key.toUpperCase(), value: pct ? `${(val * 100).toFixed(1)}%` : val.toFixed(4) };
}

function metricRows(
  metrics: Record<string, number | boolean | null> | null,
  taskType: TaskType | null,
) {
  if (!metrics) return [];
  const keys =
    taskType === "classification" ? ["accuracy", "f1", "precision", "recall", "roc_auc"] :
    taskType === "forecasting"    ? ["mae", "rmse", "mape", "r2"] :
                                    ["r2", "mae", "rmse", "mape"];
  return keys
    .map((k) => {
      const v = metrics[k];
      if (v === null || v === undefined || typeof v === "boolean") return null;
      const pct = ["r2", "f1", "accuracy", "precision", "recall", "roc_auc"].includes(k);
      return { key: k.toUpperCase(), value: pct ? `${(v * 100).toFixed(1)}%` : v.toFixed(4) };
    })
    .filter(Boolean) as { key: string; value: string }[];
}

function formatDate(iso: string) {
  return new Date(iso).toLocaleDateString(undefined, {
    year: "numeric", month: "short", day: "numeric",
  });
}

// ── main page ─────────────────────────────────────────────────────────────────
export default function HistoryPage() {
  const navigate = useNavigate();
  const [jobs, setJobs] = useState<HistoryJob[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [expanded, setExpanded] = useState<string | null>(null);

  // ── Retrain modal state ───────────────────────────────────────────────────
  const [retrainJobId, setRetrainJobId] = useState<string | null>(null);
  const [retrainFile, setRetrainFile] = useState<File | null>(null);
  const [retrainBusy, setRetrainBusy] = useState(false);
  const [retrainStatus, setRetrainStatus] = useState<RetrainStatusResponse | null>(null);
  const [retrainSubmitError, setRetrainSubmitError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const pollRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const stopPolling = useCallback(() => {
    if (pollRef.current) { clearTimeout(pollRef.current); pollRef.current = null; }
  }, []);

  const startPolling = useCallback((jobId: string) => {
    stopPolling();
    const tick = async () => {
      try {
        const s = await getRetrainStatus(jobId);
        setRetrainStatus(s);
        if (s.busy) {
          pollRef.current = setTimeout(tick, 2000);
        } else {
          setRetrainBusy(false);
          // Refresh history list so update_count reflects the change
          getHistory().then(setJobs).catch(() => {});
        }
      } catch {
        setRetrainBusy(false);
        stopPolling();
      }
    };
    pollRef.current = setTimeout(tick, 2000);
  }, [stopPolling]);

  // Cleanup on unmount
  useEffect(() => () => stopPolling(), [stopPolling]);

  const openRetrain = (jobId: string) => {
    stopPolling();
    setRetrainJobId(jobId);
    setRetrainFile(null);
    setRetrainBusy(false);
    setRetrainStatus(null);
    setRetrainSubmitError(null);
  };
  const closeRetrain = () => {
    stopPolling();
    setRetrainJobId(null);
  };

  const handleRetrainSubmit = async () => {
    if (!retrainJobId || !retrainFile) return;
    setRetrainBusy(true);
    setRetrainSubmitError(null);
    setRetrainStatus(null);
    try {
      await retrainModel(retrainJobId, retrainFile);
      startPolling(retrainJobId);
    } catch (e) {
      setRetrainBusy(false);
      setRetrainSubmitError(e instanceof Error ? e.message : "Failed to start retrain.");
    }
  };

  useEffect(() => {
    getHistory()
      .then(setJobs)
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load history"))
      .finally(() => setLoading(false));
  }, []);

  const trainedJobs = jobs.filter((j) =>
    ["trained", "deployed", "validated", "improved"].includes(j.stage)
  );
  const inProgressJobs = jobs.filter(
    (j) => !["trained", "deployed", "validated", "improved", "error"].includes(j.stage)
  );
  const errorJobs = jobs.filter((j) => j.stage === "error");

  return (
    <div className="min-h-screen bg-white text-gray-900">
      <Navbar />

      {/* Page header */}
      <div
        className="relative overflow-hidden"
        style={{
          backgroundImage: 'url("/Header-background.webp")',
          backgroundSize: "cover",
          backgroundPosition: "center 30%",
          paddingTop: "120px",
          paddingBottom: "60px",
        }}
      >
        <div className="absolute -top-[10%] -right-[5%] w-1/2 h-[70%] bg-pulse-gradient opacity-20 blur-3xl rounded-full" />
        <div className="relative container px-4 sm:px-6 lg:px-8">
          <div className="pulse-chip mb-4 opacity-0 animate-fade-in" style={{ animationDelay: "0.1s" }}>
            <span className="inline-flex items-center justify-center w-5 h-5 rounded-full bg-pulse-500 text-white mr-2">
              <Database size={11} />
            </span>
            <span>Training History</span>
          </div>
          <h1 className="text-4xl md:text-5xl font-display font-bold tracking-tight text-gray-900">
            Your Models
          </h1>
          <p className="mt-3 text-lg text-gray-600 max-w-xl">
            All your trained models, metrics, and prediction endpoints in one place.
          </p>
        </div>
      </div>

      {/* Content */}
      <main className="container px-4 sm:px-6 lg:px-8 py-12 max-w-5xl mx-auto">
        {loading && (
          <div className="flex items-center gap-2 text-gray-500 py-16 justify-center">
            <Loader2 size={18} className="animate-spin" />
            <span className="text-sm">Loading history…</span>
          </div>
        )}

        {error && (
          <div className="flex items-center gap-3 rounded-2xl border border-red-200 bg-red-50 px-5 py-4 text-sm text-red-700">
            <AlertCircle size={16} className="shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {!loading && !error && jobs.length === 0 && (
          <div className="rounded-2xl border border-gray-200 bg-gray-50 p-12 text-center">
            <div className="mx-auto mb-4 w-14 h-14 rounded-2xl bg-pulse-100 flex items-center justify-center">
              <Database size={24} className="text-pulse-500" />
            </div>
            <p className="text-gray-900 font-semibold text-lg">No training runs yet</p>
            <p className="mt-2 text-sm text-gray-500">
              Upload a dataset and complete a training run — it will appear here.
            </p>
            <button
              onClick={() => navigate("/try-now")}
              className="mt-6 inline-flex items-center gap-2 rounded-full bg-gradient-to-r from-pulse-500 via-orange-500 to-purple-600 px-6 py-2.5 text-sm font-semibold text-white shadow-md hover:opacity-90 transition"
            >
              Start a run <ArrowRight size={14} />
            </button>
          </div>
        )}

        {/* Trained / Deployed */}
        {trainedJobs.length > 0 && (
          <section className="mb-10">
            <SectionHeading icon={<CheckCircle2 size={13} />} label={`Trained Models (${trainedJobs.length})`} />
            <div className="space-y-3">
              {trainedJobs.map((job) => (
                <JobCard
                  key={job.job_id}
                  job={job}
                  expanded={expanded === job.job_id}
                  onToggle={() => setExpanded(expanded === job.job_id ? null : job.job_id)}
                  onContinue={() => navigate(`/try-now?job=${job.job_id}`)}
                  onRetrain={() => openRetrain(job.job_id)}
                />
              ))}
            </div>
          </section>
        )}

        {/* In progress */}
        {inProgressJobs.length > 0 && (
          <section className="mb-10">
            <SectionHeading icon={<Activity size={13} />} label={`In Progress (${inProgressJobs.length})`} />
            <div className="space-y-3">
              {inProgressJobs.map((job) => (
                <JobCard
                  key={job.job_id}
                  job={job}
                  expanded={expanded === job.job_id}
                  onToggle={() => setExpanded(expanded === job.job_id ? null : job.job_id)}
                  onContinue={() => navigate(`/try-now?job=${job.job_id}`)}
                />
              ))}
            </div>
          </section>
        )}

        {/* Errors */}
        {errorJobs.length > 0 && (
          <section>
            <SectionHeading icon={<AlertCircle size={13} />} label={`Failed Runs (${errorJobs.length})`} />
            <div className="space-y-3">
              {errorJobs.map((job) => (
                <JobCard
                  key={job.job_id}
                  job={job}
                  expanded={expanded === job.job_id}
                  onToggle={() => setExpanded(expanded === job.job_id ? null : job.job_id)}
                  onContinue={() => navigate(`/try-now?job=${job.job_id}`)}
                />
              ))}
            </div>
          </section>
        )}
      </main>

      {/* ── Retrain modal ──────────────────────────────────────────────────── */}
      {retrainJobId && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 backdrop-blur-sm px-4">
          <div className="bg-white rounded-2xl shadow-2xl w-full max-w-lg border border-gray-200 overflow-hidden">

            {/* Header */}
            <div className="flex items-center justify-between px-6 py-4 border-b border-gray-100">
              <div className="flex items-center gap-2">
                <RefreshCw size={16} className="text-pulse-500" />
                <h3 className="font-semibold text-gray-900 text-sm">Update Model with New Data</h3>
              </div>
              <button onClick={closeRetrain} className="text-gray-400 hover:text-gray-600 transition">
                <X size={16} />
              </button>
            </div>

            <div className="px-6 py-5 space-y-5">
              {/* Phase: upload (before submit) */}
              {!retrainBusy && !retrainStatus && (
                <>
                  <p className="text-sm text-gray-500">
                    Upload a CSV with new rows. IntelliModel will preprocess them with the
                    existing plan, combine with old data, and retrain — swapping the model
                    only if metrics improve.
                  </p>

                  {/* Drop zone */}
                  <div
                    onClick={() => fileInputRef.current?.click()}
                    className="border-2 border-dashed border-gray-200 rounded-xl p-8 text-center cursor-pointer hover:border-pulse-300 hover:bg-pulse-50/30 transition-colors"
                  >
                    {retrainFile ? (
                      <div className="space-y-1">
                        <div className="mx-auto w-10 h-10 rounded-xl bg-pulse-100 flex items-center justify-center">
                          <CheckCircle2 size={18} className="text-pulse-600" />
                        </div>
                        <p className="text-sm font-medium text-gray-800">{retrainFile.name}</p>
                        <p className="text-xs text-gray-400">
                          {(retrainFile.size / 1024).toFixed(1)} KB — click to change
                        </p>
                      </div>
                    ) : (
                      <div className="space-y-2">
                        <div className="mx-auto w-10 h-10 rounded-xl bg-gray-100 flex items-center justify-center">
                          <Upload size={18} className="text-gray-400" />
                        </div>
                        <p className="text-sm text-gray-500">Click to upload new CSV data</p>
                      </div>
                    )}
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept=".csv"
                      className="hidden"
                      onChange={(e) => setRetrainFile(e.target.files?.[0] ?? null)}
                    />
                  </div>

                  {retrainSubmitError && (
                    <div className="flex items-center gap-2 text-xs text-red-600 bg-red-50 border border-red-200 rounded-xl px-3 py-2">
                      <AlertCircle size={13} className="shrink-0" /> {retrainSubmitError}
                    </div>
                  )}

                  <button
                    disabled={!retrainFile}
                    onClick={handleRetrainSubmit}
                    className="w-full rounded-xl bg-gradient-to-r from-pulse-500 via-orange-500 to-purple-600 px-4 py-2.5 text-sm font-semibold text-white shadow disabled:opacity-40 hover:opacity-90 transition"
                  >
                    Start Retraining
                  </button>
                </>
              )}

              {/* Phase: in progress */}
              {retrainBusy && (
                <div className="flex flex-col items-center gap-3 py-8">
                  <Loader2 size={28} className="animate-spin text-pulse-500" />
                  <p className="text-sm font-medium text-gray-700">Retraining in progress…</p>
                  <p className="text-xs text-gray-400 text-center max-w-xs">
                    Preprocessing new data, combining with old, training, and evaluating.
                    This may take a few minutes.
                  </p>
                </div>
              )}

              {/* Phase: done */}
              {!retrainBusy && retrainStatus?.started && (
                <RetrainResultPanel status={retrainStatus} onClose={closeRetrain} />
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ── section heading ───────────────────────────────────────────────────────────
function SectionHeading({ icon, label }: { icon: React.ReactNode; label: string }) {
  return (
    <h2 className="text-xs font-semibold uppercase tracking-widest text-gray-400 mb-4 flex items-center gap-2">
      {icon} {label}
    </h2>
  );
}

// ── job card ──────────────────────────────────────────────────────────────────
function JobCard({
  job,
  expanded,
  onToggle,
  onContinue,
  onRetrain,
}: {
  job: HistoryJob;
  expanded: boolean;
  onToggle: () => void;
  onContinue: () => void;
  onRetrain?: () => void;
}) {
  const badge = stageBadge(job.stage, job.busy);
  const primary = primaryMetric(job.metrics, job.task_type);
  const rows = metricRows(job.metrics, job.task_type);
  const isDeployable = ["trained", "deployed"].includes(job.stage);

  return (
    <div className="rounded-2xl border border-gray-200 bg-white shadow-sm overflow-hidden transition-shadow hover:shadow-md">
      {/* Header row */}
      <button
        onClick={onToggle}
        className="w-full flex items-center gap-4 px-5 py-4 text-left hover:bg-gray-50 transition-colors"
      >
        {/* Icon */}
        <div className="shrink-0 w-10 h-10 rounded-xl bg-pulse-100 flex items-center justify-center">
          <Cpu size={16} className="text-pulse-600" />
        </div>

        {/* Main info */}
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="font-semibold text-gray-900 truncate">
              {job.dataset_name ?? job.job_id.slice(0, 8)}
            </span>
            <span className={`text-[11px] font-medium px-2 py-0.5 rounded-full border ${badge.color}`}>
              {badge.label}
            </span>
            {job.busy && <Loader2 size={12} className="animate-spin text-blue-500" />}
          </div>
          <div className="mt-0.5 flex items-center gap-3 text-xs text-gray-400 flex-wrap">
            {job.target_column && (
              <span className="flex items-center gap-1">
                <Target size={10} /> {job.target_column}
              </span>
            )}
            {job.model_name && (
              <span className="flex items-center gap-1">
                <BarChart3 size={10} /> {job.model_name}
              </span>
            )}
            {job.task_type && (
              <span className="capitalize">{job.task_type}</span>
            )}
            <span className="flex items-center gap-1">
              <Clock size={10} /> {formatDate(job.created_at)}
            </span>
          </div>
        </div>

        {/* Primary metric */}
        {primary && (
          <div className="shrink-0 text-right hidden sm:block">
            <div className="text-xl font-bold text-gray-900">{primary.value}</div>
            <div className="text-[10px] text-gray-400 uppercase">{primary.key}</div>
          </div>
        )}

        <ChevronRight
          size={16}
          className={`shrink-0 text-gray-400 transition-transform duration-200 ${expanded ? "rotate-90" : ""}`}
        />
      </button>

      {/* Expanded detail */}
      {expanded && (
        <div className="border-t border-gray-100 px-5 py-5 space-y-5 bg-gray-50/50">

          {/* Goal */}
          {job.goal && (
            <div>
              <Label>Goal</Label>
              <p className="mt-1 text-sm text-gray-600">{job.goal}</p>
            </div>
          )}

          {/* Metrics grid */}
          {rows.length > 0 && (
            <div>
              <Label>Metrics</Label>
              <div className="mt-2 grid grid-cols-2 sm:grid-cols-4 gap-2">
                {rows.map((r) => (
                  <div
                    key={r.key}
                    className="rounded-xl border border-gray-200 bg-white px-3 py-3 text-center shadow-sm"
                  >
                    <div className="text-lg font-bold text-gray-900">{r.value}</div>
                    <div className="text-[10px] text-gray-400 mt-0.5 uppercase">{r.key}</div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Endpoints */}
          {isDeployable && (
            <div>
              <Label>Predict Endpoints</Label>
              <div className="mt-2 space-y-2 font-mono text-xs">
                <EndpointRow
                  method="POST"
                  path={`/api/predict/${job.job_id}`}
                  note='body: { "features": {...}, "raw": false }'
                />
                <EndpointRow
                  method="POST"
                  path={`/api/predict/${job.job_id}`}
                  note='body: { "features": {...}, "raw": true }  ← raw values'
                />
                <EndpointRow
                  method="GET"
                  path={`/api/features/${job.job_id}`}
                  note="returns processed + raw feature names"
                />
              </div>
            </div>
          )}

          {/* Footer */}
          <div className="flex items-center justify-between pt-1 flex-wrap gap-2">
            <div className="flex flex-col gap-0.5">
              <span className="text-[11px] text-gray-400 font-mono">
                Job ID: {job.job_id}
              </span>
              {(job.update_count ?? 0) > 0 && (
                <span className="text-[11px] text-indigo-500">
                  Updated {job.update_count}× with new data
                  {job.last_retrained_at && ` — last ${formatDate(job.last_retrained_at)}`}
                </span>
              )}
            </div>
            <div className="flex items-center gap-2">
              {isDeployable && onRetrain && (
                <button
                  onClick={(e) => { e.stopPropagation(); onRetrain(); }}
                  className="flex items-center gap-1.5 rounded-full border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-medium text-indigo-700 hover:bg-indigo-100 transition-colors shadow-sm"
                >
                  <RefreshCw size={11} /> Update Model
                </button>
              )}
              <button
                onClick={onContinue}
                className="flex items-center gap-1.5 rounded-full border border-gray-200 bg-white px-4 py-1.5 text-xs font-medium text-gray-700 hover:border-pulse-400 hover:text-pulse-600 transition-colors shadow-sm"
              >
                {isDeployable ? "Re-open pipeline" : "Continue pipeline"}
                <ChevronRight size={12} />
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function Label({ children }: { children: React.ReactNode }) {
  return (
    <div className="text-[11px] font-semibold uppercase tracking-widest text-gray-400">
      {children}
    </div>
  );
}

function EndpointRow({ method, path, note }: { method: string; path: string; note: string }) {
  const methodColor = method === "GET" ? "text-green-600" : "text-orange-500";
  return (
    <div className="rounded-xl border border-gray-200 bg-white px-4 py-2.5 flex flex-wrap gap-x-2 items-baseline">
      <span className={`font-bold shrink-0 ${methodColor}`}>{method}</span>
      <span className="text-gray-700 break-all">{path}</span>
      <span className="text-gray-400 text-[10px]">{note}</span>
    </div>
  );
}

// ── RetrainResultPanel ────────────────────────────────────────────────────────
function RetrainResultPanel({
  status,
  onClose,
}: {
  status: RetrainStatusResponse;
  onClose: () => void;
}) {
  const r = status.result;
  const err = status.error || r?.error;

  if (err) {
    return (
      <div className="space-y-4">
        <div className="flex items-start gap-2 text-sm text-red-700 bg-red-50 border border-red-200 rounded-xl px-4 py-3">
          <AlertCircle size={15} className="shrink-0 mt-0.5" />
          <span>{err}</span>
        </div>
        <button
          onClick={onClose}
          className="w-full rounded-xl border border-gray-200 py-2 text-sm text-gray-600 hover:bg-gray-50 transition"
        >
          Close
        </button>
      </div>
    );
  }

  if (!r) return null;

  const improved = r.improved;
  const allKeys = Array.from(
    new Set([...Object.keys(r.old_metrics), ...Object.keys(r.new_metrics)])
  ).filter((k) => typeof r.old_metrics[k] === "number" || typeof r.new_metrics[k] === "number");

  const pctKeys = new Set(["r2", "f1", "accuracy", "precision", "recall", "roc_auc"]);

  function fmt(key: string, val: number | undefined) {
    if (val === undefined || val === null) return "—";
    if (pctKeys.has(key)) return `${(val * 100).toFixed(2)}%`;
    return val.toFixed(4);
  }

  function DeltaIcon({ delta }: { delta: number | undefined }) {
    if (delta === undefined || Math.abs(delta ?? 0) < 1e-6) return <Minus size={12} className="text-gray-300" />;
    return delta > 0
      ? <TrendingUp size={12} className="text-green-500" />
      : <TrendingDown size={12} className="text-red-400" />;
  }

  return (
    <div className="space-y-5">
      {/* Result banner */}
      <div
        className={`flex items-start gap-3 rounded-xl px-4 py-3 text-sm border ${
          improved
            ? "bg-green-50 border-green-200 text-green-800"
            : "bg-amber-50 border-amber-200 text-amber-800"
        }`}
      >
        {improved ? <TrendingUp size={15} className="shrink-0 mt-0.5" /> : <Minus size={15} className="shrink-0 mt-0.5" />}
        <span>{r.message}</span>
      </div>

      {/* Metrics table */}
      {allKeys.length > 0 && (
        <div>
          <div className="text-[11px] font-semibold uppercase tracking-widest text-gray-400 mb-2">
            Before vs After
          </div>
          <div className="rounded-xl border border-gray-200 overflow-hidden text-xs">
            <table className="w-full">
              <thead>
                <tr className="bg-gray-50 text-gray-500 uppercase text-[10px] tracking-wide">
                  <th className="text-left px-3 py-2">Metric</th>
                  <th className="text-right px-3 py-2">Before</th>
                  <th className="text-right px-3 py-2">After</th>
                  <th className="text-right px-3 py-2">Δ</th>
                </tr>
              </thead>
              <tbody>
                {allKeys.map((k) => {
                  const d = r.delta?.[k];
                  return (
                    <tr key={k} className="border-t border-gray-100">
                      <td className="px-3 py-2 font-mono text-gray-700 uppercase">{k}</td>
                      <td className="px-3 py-2 text-right text-gray-500">{fmt(k, r.old_metrics[k])}</td>
                      <td className="px-3 py-2 text-right font-semibold text-gray-800">{fmt(k, r.new_metrics[k])}</td>
                      <td className="px-3 py-2 text-right">
                        <span className="flex items-center justify-end gap-1">
                          <DeltaIcon delta={d} />
                          {d !== undefined && Math.abs(d) > 1e-6 ? (
                            <span className={d > 0 ? "text-green-600" : "text-red-500"}>
                              {d > 0 ? "+" : ""}{pctKeys.has(k) ? `${(d * 100).toFixed(2)}%` : d.toFixed(4)}
                            </span>
                          ) : (
                            <span className="text-gray-300">—</span>
                          )}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <button
        onClick={onClose}
        className="w-full rounded-xl border border-gray-200 py-2 text-sm text-gray-600 hover:bg-gray-50 transition"
      >
        Done
      </button>
    </div>
  );
}
