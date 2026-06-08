import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "X For You Algorithm — Live Demo",
  description: "Interactive demo of the X For You feed algorithm: Phoenix two-tower retrieval and Grok-based transformer ranking.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-black text-white">{children}</body>
    </html>
  );
}
