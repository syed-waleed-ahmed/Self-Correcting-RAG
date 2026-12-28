import type { Metadata } from "next";
import { Moved } from "@/components/moved";

export const metadata: Metadata = { title: "Agent", alternates: { canonical: "/" }, robots: { index: false } };

export default function AgentPage() {
  return <Moved query="?mode=agent" />;
}
