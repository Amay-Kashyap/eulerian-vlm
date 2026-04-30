/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#18212d",
        shell: "#f3efe6",
        pulse: "#d95b43",
        tide: "#3e7c73",
        mist: "#dfe8e4",
      },
      fontFamily: {
        sans: ['"Space Grotesk"', "Segoe UI", "sans-serif"],
        display: ['"Fraunces"', "Georgia", "serif"],
      },
      boxShadow: {
        soft: "0 20px 60px rgba(24, 33, 45, 0.12)",
      },
    },
  },
  plugins: [],
};
