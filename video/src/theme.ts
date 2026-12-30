import "@fontsource-variable/bricolage-grotesque";
import "@fontsource-variable/jetbrains-mono";
import { continueRender, delayRender } from "remotion";

export const INK = "#0D0709";
export const CRIMSON = "#BE1130";
export const HOT = "#FF3B52";
export const CREAM = "#FAF1DF";
export const BLUSH = "#FFB9B4";

export const DISPLAY = "'Bricolage Grotesque Variable'";
export const MONO = "'JetBrains Mono Variable'";

const fonts = delayRender("loading fonts");
Promise.all([
  document.fonts.load(`700 80px ${DISPLAY}`, "brmbg"),
  document.fonts.load(`800 100px ${DISPLAY}`, "brmbg"),
  document.fonts.load(`600 40px ${MONO}`, "$ brmbg"),
]).then((loaded) => {
  if (loaded.some((faces) => faces.length === 0)) {
    throw new Error("a font did not load");
  }
  continueRender(fonts);
});
