import { CircleAlert, LoaderCircle } from "lucide-react";
import type { ButtonHTMLAttributes, HTMLAttributes, ReactNode } from "react";
import { STATUS_LABEL } from "../lib/format";

export function cx(...parts: (string | false | null | undefined)[]): string {
  return parts.filter(Boolean).join(" ");
}

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "primary" | "secondary" | "ghost" | "danger";
  size?: "md" | "sm";
  busy?: boolean;
  icon?: ReactNode;
};

export function Button({ variant = "secondary", size = "md", busy, icon, className, children, disabled, ...rest }: ButtonProps) {
  return (
    <button
      {...rest}
      disabled={disabled || busy}
      aria-busy={busy || undefined}
      className={cx(
        "inline-flex items-center justify-center gap-2 rounded-[10px] font-medium whitespace-nowrap select-none",
        "transition-[background-color,border-color,color,transform,box-shadow] duration-150 active:scale-[.98]",
        "disabled:opacity-55 disabled:cursor-not-allowed disabled:active:scale-100 cursor-pointer",
        size === "md" ? "min-h-11 px-4 text-sm" : "min-h-9 px-3 text-[13px]",
        variant === "primary" && "bg-accent text-white hover:bg-accent-strong shadow-[0_1px_0_rgba(11,27,43,.08)] dark:text-[#0a111c]",
        variant === "secondary" && "border border-line bg-card text-ink hover:bg-card-2 hover:border-thread",
        variant === "ghost" && "text-ink hover:bg-card-2",
        variant === "danger" && "border border-warn-line bg-card text-warn-ink hover:bg-warn-soft",
        className,
      )}
    >
      {busy ? <LoaderCircle className="size-4 animate-spin" aria-hidden /> : icon}
      {children}
    </button>
  );
}

export function Card({ className, ...rest }: HTMLAttributes<HTMLElement>) {
  return <section {...rest} className={cx("rounded-[14px] border border-line bg-card", className)} />;
}

export function Eyebrow({ className, ...rest }: HTMLAttributes<HTMLSpanElement>) {
  return <span {...rest} className={cx("font-mono text-[11.5px] tracking-[0.08em] uppercase text-muted", className)} />;
}

export function Badge({ tone = "neutral", children, className }: { tone?: "neutral" | "accent" | "warn"; children: ReactNode; className?: string }) {
  return (
    <span
      className={cx(
        "inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 font-mono text-[11.5px] whitespace-nowrap",
        tone === "neutral" && "bg-card-2 text-muted border border-line-soft",
        tone === "accent" && "bg-accent-soft text-accent-ink",
        tone === "warn" && "bg-warn-soft text-warn-ink",
        className,
      )}
    >
      {children}
    </span>
  );
}

const ACTIVE = new Set(["queued", "pending", "planning", "executing", "verifying", "retrying", "synthesizing"]);

export function StatusPill({ status, className }: { status: string; className?: string }) {
  const active = ACTIVE.has(status);
  const tone =
    status === "completed" ? "accent" : status === "waiting_approval" || status === "failed" || status === "rejected" ? "warn" : "neutral";
  return (
    <Badge tone={tone} className={className}>
      <span className="relative inline-flex size-2">
        {active && <span className="absolute inset-0 animate-ping rounded-full bg-accent opacity-60" />}
        <span
          className={cx(
            "relative inline-flex size-2 rounded-full",
            active ? "bg-accent" : tone === "accent" ? "bg-accent" : tone === "warn" ? "bg-warn" : "bg-thread",
          )}
        />
      </span>
      {STATUS_LABEL[status] ?? status}
    </Badge>
  );
}

export function ErrorBanner({ children, action }: { children: ReactNode; action?: ReactNode }) {
  return (
    <div role="alert" className="flex flex-wrap items-start gap-3 rounded-[12px] border border-warn-line bg-warn-soft px-4 py-3 text-warn-ink">
      <CircleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
      <div className="min-w-0 flex-1 text-sm">{children}</div>
      {action}
    </div>
  );
}

export function Skeleton({ className }: { className?: string }) {
  return <div aria-hidden className={cx("animate-pulse rounded-[10px] bg-line-soft", className)} />;
}

export function Logo({ className }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 28 28" fill="none" aria-hidden>
      <circle cx="5" cy="7" r="3" className="fill-ink" />
      <circle cx="5" cy="21" r="3" className="fill-ink" />
      <circle cx="23" cy="14" r="3.5" className="fill-accent" />
      <path d="M8 7c7 0 7 7 12 7M8 21c7 0 7-7 12-7" className="stroke-accent" strokeWidth="1.8" strokeLinecap="round" />
    </svg>
  );
}
