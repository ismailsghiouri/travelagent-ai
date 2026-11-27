import typography from "@tailwindcss/typography";
import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{ts,tsx}"],
  // Dark mode follows the `dark` class on <html>, set from the saved choice or the OS.
  darkMode: "class",
  theme: {
    extend: {},
  },
  plugins: [typography],
};

export default config;
