import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        wedora: {
          DEFAULT: "#8B2942",
          light: "#a8425c",
          dark: "#6c1f33",
        },
      },
    },
  },
  plugins: [require("@tailwindcss/typography")],
};

export default config;
