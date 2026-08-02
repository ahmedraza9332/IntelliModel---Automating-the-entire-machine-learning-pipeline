import { useEffect, useRef, useState } from "react";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Loader2 } from "lucide-react";
import { GoogleLogin } from "@react-oauth/google";
import { toast } from "sonner";
import { Toaster as Sonner } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import Navbar from "@/components/landing/Navbar";

import { getAuthMe, signInWithGoogle } from "@/api/client";
import LandingPage from "@/pages/LandingPage";
import PipelineView from "@/PipelineView";
import HistoryPage from "@/pages/HistoryPage";

const queryClient = new QueryClient();

function RequireAuth({ children }: { children: JSX.Element }) {
  const [checking, setChecking] = useState(true);
  const [signedIn, setSignedIn] = useState(false);
  const [signingIn, setSigningIn] = useState(false);
  const notifiedRef = useRef(false);

  useEffect(() => {
    let cancelled = false;
    getAuthMe()
      .then((user) => {
        if (!cancelled) setSignedIn(Boolean(user));
      })
      .finally(() => {
        if (!cancelled) setChecking(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!checking && !signedIn && !notifiedRef.current) {
      notifiedRef.current = true;
      toast.error("Google sign in required.");
    }
  }, [checking, signedIn]);

  if (checking) {
    return (
      <div className="min-h-screen bg-white flex items-center justify-center">
        <div className="flex items-center gap-2 text-gray-400">
          <Loader2 size={18} className="animate-spin" />
          <span className="text-sm">Checking sign-in…</span>
        </div>
      </div>
    );
  }

  if (!signedIn) {
    return (
      <div className="min-h-screen bg-white text-gray-900 relative overflow-hidden">
        <Navbar />
        {/* Subtle background accent matching the landing page */}
        <div className="absolute -top-32 -right-32 w-[600px] h-[600px] bg-pulse-gradient opacity-10 blur-3xl rounded-full pointer-events-none" />
        <div className="absolute -bottom-32 -left-32 w-[500px] h-[500px] bg-purple-200 opacity-20 blur-3xl rounded-full pointer-events-none" />

        <main className="relative min-h-screen flex items-center justify-center px-4">
          <div className="w-full max-w-sm rounded-2xl border border-gray-200 bg-white shadow-elegant p-8 text-center">
            {/* Chip */}
            <div className="inline-flex items-center px-3 py-1 rounded-full text-xs font-medium bg-pulse-100 text-pulse-600 border border-pulse-200 mb-5">
              <span className="inline-flex items-center justify-center w-4 h-4 rounded-full bg-pulse-500 text-white mr-1.5 text-[10px]">✦</span>
              IntelliModel
            </div>
            <h1 className="text-2xl font-display font-bold text-gray-900 tracking-tight">
              Sign in to continue
            </h1>
            <p className="mt-2 text-sm text-gray-500">
              Use your Google account to access the ML pipeline.
            </p>
            <div className="mt-7 flex justify-center">
              {signingIn ? (
                <div className="flex items-center gap-2 text-gray-500">
                  <Loader2 size={18} className="animate-spin" />
                  <span className="text-sm">Signing you in…</span>
                </div>
              ) : (
                <GoogleLogin
                  onSuccess={async (res) => {
                    if (!res.credential) {
                      toast.error("Google credential was not returned.");
                      return;
                    }
                    try {
                      setSigningIn(true);
                      await signInWithGoogle(res.credential);
                      setSignedIn(true);
                      toast.success("Signed in");
                    } catch (e) {
                      toast.error(e instanceof Error ? e.message : "Sign-in failed");
                    } finally {
                      setSigningIn(false);
                    }
                  }}
                  onError={() => toast.error("Google Sign-In error")}
                  useOneTap={false}
                  size="large"
                  text="signin_with"
                  theme="outline"
                  shape="pill"
                />
              )}
            </div>
          </div>
        </main>
      </div>
    );
  }

  return children;
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <TooltipProvider>
        <Sonner
          theme="light"
          toastOptions={{
            classNames: {
              toast: "bg-white border border-slate-200 text-slate-900 shadow-lg",
              title: "text-slate-900 font-medium",
              description: "text-slate-500",
            },
          }}
        />
        <BrowserRouter>
          <Routes>
            <Route path="/" element={<LandingPage />} />
            <Route
              path="/try-now"
              element={
                <RequireAuth>
                  <PipelineView />
                </RequireAuth>
              }
            />
            <Route
              path="/history"
              element={
                <RequireAuth>
                  <HistoryPage />
                </RequireAuth>
              }
            />
            <Route path="*" element={<LandingPage />} />
          </Routes>
        </BrowserRouter>
      </TooltipProvider>
    </QueryClientProvider>
  );
}
