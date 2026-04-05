import React, { useState } from "react";
import { useNavigate } from "react-router-dom";

export default function Landing() {
  const [loading, setLoading] = useState(false);
  const navigate = useNavigate();
  const API = process.env.REACT_APP_API_BASE || "http://localhost:8000";

  const handleFileChange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    setLoading(true);

    const formData = new FormData();
    formData.append("video", file);

    try {
      await fetch(`${API}/upload`, {
        method: "POST",
        body: formData
      });

      // ✅ Go to workspace after processing
      navigate("/viewer");

    } catch (err) {
      alert("Upload failed. Backend not running.");
      setLoading(false);
    }
  };

  return (
    <div className="page">
      
      {/* Diagonal Shapes */}
      <div className="shape shape-top-left" />
      <div className="shape shape-bottom-right" />

      {/* Logo */}
      <div className="logo-title">
        <span className="small-title">PEAK</span>
        <span className="small-sub">LOGOTYPE</span>
      </div>

      {/* Description */}
      <div className="top-description">
        Peak blends functional innovation and contemporary design, offering
        performance-driven apparel crafted from breathable, durable materials
        with an aesthetic that transitions seamlessly between workouts and casual wear.
      </div>

      {/* Center Logo */}
      <div className="center-logo">PEAK</div>

      {/* Upload Button */}
      <div className="upload-container">
        {!loading ? (
          <button
            className="upload-btn"
            onClick={() => document.getElementById("fileInput").click()}
          >
            Upload Video
          </button>
        ) : (
          <div className="loader"></div>
        )}

        <input
          type="file"
          id="fileInput"
          accept="video/*"
          hidden
          onChange={handleFileChange}
        />
      </div>


      {/* Bottom Center Tagline */}
      <div className="tagline">
        COMPREHENSIVE TOOL TO ASSESS YOUR BATTING TECHNIQUE
      </div>
    </div>
  );
}
