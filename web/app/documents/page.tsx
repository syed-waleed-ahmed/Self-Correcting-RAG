import type { Metadata } from "next";
import { Moved } from "@/components/moved";

export const metadata: Metadata = { title: "My documents", alternates: { canonical: "/" }, robots: { index: false } };

export default function DocumentsPage() {
  return <Moved />;
}
