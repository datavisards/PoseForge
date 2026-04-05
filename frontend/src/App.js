import { Routes, Route } from "react-router-dom";
import Analysis from "./Analysis";

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<Analysis />} />
      <Route path="*" element={<Analysis />} />
    </Routes>
  );
}
