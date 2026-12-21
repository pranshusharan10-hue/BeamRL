import "@fontsource-variable/manrope";
import "@fontsource/ibm-plex-mono/400.css";
import "./style.css";

export const metadata = {
  icons: { icon: "/beam.svg" },
  title: "BeamRL · Vehicular beam tracking",
  description:
    "Compare beam tracking policies in a moving mmWave link and explore DeepSense measurement replay.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
