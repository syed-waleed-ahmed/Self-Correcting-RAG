import type { ReactNode } from "react";

// One set of 16 px line icons, all drawn with the same stroke. They always stand beside a
// label or inside a labelled button, so they are hidden from screen readers.

export interface IconProps {
  className?: string;
}

function Icon({ className = "", children }: IconProps & { children: ReactNode }) {
  return (
    <svg
      viewBox="0 0 16 16"
      className={`h-4 w-4 shrink-0 ${className}`}
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {children}
    </svg>
  );
}

export const CheckIcon = (props: IconProps) => (
  <Icon {...props}>
    <path d="M3 8.5l3.2 3L13 4.5" />
  </Icon>
);

export const CrossIcon = (props: IconProps) => (
  <Icon {...props}>
    <path d="M4 4l8 8M12 4l-8 8" />
  </Icon>
);

/** The self-correction loop: work that was sent back, or a search that was repeated. */
export const LoopIcon = (props: IconProps) => (
  <Icon {...props}>
    <path d="M12.5 9.5A4.75 4.75 0 1 1 11 4.2M11.4 1.6l-.2 2.9 2.9.3" />
  </Icon>
);

export const WarningIcon = (props: IconProps) => (
  <Icon {...props}>
    <path d="M8 2l6.5 11.5h-13zM8 6.5v3M8 11.5v.01" />
  </Icon>
);

export const MenuIcon = (props: IconProps) => (
  <Icon {...props}>
    <path d="M2 4h12M2 8h12M2 12h12" />
  </Icon>
);

export const LeftPanelIcon = (props: IconProps) => (
  <Icon {...props}>
    <path d="M2 3h12v10H2zM6 3v10" />
  </Icon>
);

export const RightPanelIcon = (props: IconProps) => (
  <Icon {...props}>
    <path d="M2 3h12v10H2zM10 3v10" />
  </Icon>
);

export const PlusIcon = (props: IconProps) => (
  <Icon {...props}>
    <path d="M8 3v10M3 8h10" />
  </Icon>
);

export const SearchIcon = (props: IconProps) => (
  <Icon {...props}>
    <path d="M7 12A5 5 0 1 0 7 2a5 5 0 0 0 0 10zM10.7 10.7L14 14" />
  </Icon>
);

export const PencilIcon = (props: IconProps) => (
  <Icon {...props}>
    <path d="M3 13l.6-2.8L11 2.8 13.2 5l-7.4 7.4z" />
  </Icon>
);

export const TrashIcon = (props: IconProps) => (
  <Icon {...props}>
    <path d="M2.5 4.5h11M6 4.5v-2h4v2M4 4.5l.6 9h6.8l.6-9M6.7 7v4M9.3 7v4" />
  </Icon>
);

export const BackIcon = (props: IconProps) => (
  <Icon {...props}>
    <path d="M9.5 3.5L5 8l4.5 4.5" />
  </Icon>
);

export const ChevronIcon = (props: IconProps) => (
  <Icon {...props}>
    <path d="M4 6l4 4 4-4" />
  </Icon>
);

export const DownloadIcon = (props: IconProps) => (
  <Icon {...props}>
    <path d="M8 2.5v7.5M4.75 7L8 10.25 11.25 7M3 13.5h10" />
  </Icon>
);

export const StopIcon = (props: IconProps) => (
  <Icon {...props}>
    <path d="M4.5 4.5h7v7h-7z" fill="currentColor" />
  </Icon>
);
