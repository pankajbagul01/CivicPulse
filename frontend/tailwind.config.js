/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#101b2d",
        canvas: "#f4f7fb",
        brand: "#4263eb",
        mint: "#dff7ed"
      }
    }
  },
  plugins: []
};