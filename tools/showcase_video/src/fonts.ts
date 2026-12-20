import { useEffect, useState } from "react";
import { continueRender, delayRender, staticFile } from "remotion";

let fontsReady = false;
let fontLoadPromise: Promise<void> | null = null;

export function loadGeistFonts(): Promise<void> {
  if (fontsReady) return Promise.resolve();
  if (!fontLoadPromise) {
    fontLoadPromise = (async () => {
      if (typeof FontFace === "undefined" || typeof document === "undefined") {
        fontsReady = true;
        return;
      }
      const sans = new FontFace(
        "Geist",
        `url('${staticFile("fonts/Geist-Variable.woff2")}') format('woff2')`,
        {
          weight: "100 900",
          style: "normal",
          display: "block",
        }
      );
      const mono = new FontFace(
        "Geist Mono",
        `url('${staticFile("fonts/GeistMono-Variable.woff2")}') format('woff2')`,
        {
          weight: "100 900",
          style: "normal",
          display: "block",
        }
      );
      const [loadedSans, loadedMono] = await Promise.all([
        sans.load(),
        mono.load(),
      ]);
      document.fonts.add(loadedSans);
      document.fonts.add(loadedMono);
      await document.fonts.ready;
      fontsReady = true;
    })();
  }
  return fontLoadPromise;
}

export function useGeistFonts(): void {
  const [handle] = useState<number | null>(() =>
    fontsReady ? null : delayRender("Loading Geist fonts")
  );

  useEffect(() => {
    let active = true;
    loadGeistFonts()
      .catch((err) => {
        console.error("Failed to load Geist fonts:", err);
      })
      .finally(() => {
        if (active && handle !== null) {
          continueRender(handle);
        }
      });
    return () => {
      active = false;
    };
  }, [handle]);
}
