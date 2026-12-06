import React from 'react';
import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';
import { CheckCircle2, AlertTriangle, Info, X } from 'lucide-react';

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function formatPercent(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  return `${(val * 100).toFixed(digits)}%`;
}

export const Card: React.FC<React.HTMLAttributes<HTMLDivElement>> = ({
  className,
  children,
  ...props
}) => (
  <div
    className={cn(
      'rounded-xl border border-white/10 bg-[#121821]',
      className
    )}
    {...props}
  >
    {children}
  </div>
);

interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  variant?: 'default' | 'green' | 'yellow' | 'red' | 'blue' | 'muted';
}

export const Badge: React.FC<BadgeProps> = ({
  variant = 'default',
  className,
  children,
  ...props
}) => {
  const styles: Record<NonNullable<BadgeProps['variant']>, string> = {
    default: 'bg-white/10 text-slate-200',
    green: 'bg-emerald-500/15 text-emerald-300',
    yellow: 'bg-amber-500/15 text-amber-300',
    red: 'bg-rose-500/15 text-rose-300',
    blue: 'bg-sky-500/15 text-sky-300',
    muted: 'bg-slate-800 text-slate-400',
  };
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium',
        styles[variant],
        className
      )}
      {...props}
    >
      {children}
    </span>
  );
};

interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'secondary' | 'ghost' | 'danger';
  size?: 'sm' | 'md' | 'lg';
}

export const Button: React.FC<ButtonProps> = ({
  variant = 'primary',
  size = 'md',
  className,
  children,
  ...props
}) => {
  const variants = {
    primary:
      'bg-emerald-500 text-slate-950 font-semibold hover:bg-emerald-400 disabled:opacity-50 disabled:pointer-events-none',
    secondary:
      'border border-white/15 bg-white/5 text-slate-100 hover:bg-white/10 disabled:opacity-50 disabled:pointer-events-none',
    ghost:
      'text-slate-300 hover:text-white hover:bg-white/5 disabled:opacity-50 disabled:pointer-events-none',
    danger:
      'bg-rose-500/15 text-rose-300 hover:bg-rose-500/25 disabled:opacity-50 disabled:pointer-events-none',
  };
  const sizes = {
    sm: 'h-8 px-3 text-xs rounded-lg',
    md: 'h-10 px-4 text-sm rounded-lg',
    lg: 'h-11 px-5 text-sm rounded-lg',
  };
  return (
    <button
      className={cn(
        'inline-flex items-center justify-center gap-2 transition-colors focus:outline-none focus:ring-2 focus:ring-emerald-500/40',
        variants[variant],
        sizes[size],
        className
      )}
      {...props}
    >
      {children}
    </button>
  );
};

export const ProgressBar: React.FC<{
  value: number;
  colorClass?: string;
  className?: string;
}> = ({ value, colorClass = 'bg-emerald-500', className }) => {
  const clamped = Math.max(0, Math.min(100, value));
  return (
    <div className={cn('h-2 w-full overflow-hidden rounded-full bg-white/10', className)}>
      <div
        className={cn('h-full rounded-full transition-all duration-300', colorClass)}
        style={{ width: `${clamped}%` }}
      />
    </div>
  );
};

export const Skeleton: React.FC<{ className?: string }> = ({ className }) => (
  <div className={cn('animate-pulse rounded-xl bg-white/5', className)} />
);

export interface ToastMessage {
  id: string;
  type: 'success' | 'error' | 'info';
  title: string;
  description?: string;
}

export const ToastContainer: React.FC<{
  toasts: ToastMessage[];
  onDismiss: (id: string) => void;
}> = ({ toasts, onDismiss }) => {
  if (!toasts.length) return null;
  return (
    <div className="fixed bottom-5 right-5 z-50 flex w-full max-w-sm flex-col gap-2 px-4 sm:px-0">
      {toasts.map((toast) => (
        <div
          key={toast.id}
          className="flex items-start gap-3 rounded-xl border border-white/15 bg-[#161E29] p-3.5 shadow-lg"
        >
          {toast.type === 'success' && <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />}
          {toast.type === 'error' && <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />}
          {toast.type === 'info' && <Info className="mt-0.5 h-4 w-4 shrink-0 text-sky-400" />}
          <div className="min-w-0 flex-1">
            <p className="text-sm font-medium text-white">{toast.title}</p>
            {toast.description && <p className="mt-0.5 text-xs text-slate-400">{toast.description}</p>}
          </div>
          <button
            onClick={() => onDismiss(toast.id)}
            className="rounded p-1 text-slate-400 hover:bg-white/10 hover:text-white"
            aria-label="Dismiss notification"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      ))}
    </div>
  );
};
