import type { Metadata, Viewport } from "next";

import { Providers } from "@/app/providers";
import "./globals.css";
import "./obsidian.css";

export const metadata: Metadata = {
  title: {
    default: "CampusOS AI | Campus operations",
    template: "%s | CampusOS AI",
  },
  description:
    "Report campus issues, coordinate work and verify resolutions.",
};

export const viewport: Viewport = {
  themeColor: "#080B12",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    // Some browser extensions add attributes to the document root before hydration.
    <html lang="en" className="h-full" suppressHydrationWarning>
      <body className="flex min-h-full flex-col">
        <Providers>{children}</Providers>
      </body>
    </html>
  );
}
