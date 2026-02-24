import React, { useState } from "react";
import axios from "axios";
import "./App.css";

const ANGLE_RANGES = {
  knee: [140, 155],
  hip: [70, 100],
  elbow: [150, 170],
  ankle: [95, 120],
  back: [35, 55],
};

function isInRange(key, value) {
  if (value == null) return false;
  const [low, high] = ANGLE_RANGES[key];
  return value >= low && value <= high;
}

function App() {
  const [file, setFile] = useState(null);
  const [previewURL, setPreviewURL] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleFileChange = (e) => {
    const f = e.target.files[0];
    setFile(f);

    if (f) {
      setPreviewURL(URL.createObjectURL(f));
      setResult(null);
    }
  };

  const handleUpload = async () => {
    if (!file) return alert("Please choose a video");

    setLoading(true);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await axios.post(
        "http://127.0.0.1:8000/analyze",
        formData
      );
      setResult(res.data);
    } catch (err) {
      alert("Make sure backend is running on port 8000!");
      console.error(err);
    }

    setLoading(false);
  };

  return (
    <div className="container">
      <h1 className="title">FIRST SAVE POINT</h1>

      {/* ================= MANUAL ================= */}
      <div className="manual-card">
        <h2>How to Use</h2>
        <ol>
          <li>Record cyclist from the side (90°)</li>
          <li>Ensure full body is visible</li>
          <li>Upload the video</li>
          <li>Wait for AI analysis</li>
          <li>Review angles and suggestions</li>
        </ol>

        <div className="tips-box">
          <strong>Best Results</strong>
          <ul>
            <li>Camera at hip height</li>
            <li>Good lighting</li>
            <li>Stable camera</li>
            <li>Side view only</li>
          </ul>
        </div>
      </div>

      <div className="upload-card">
        <input
          type="file"
          accept="video/*"
          onChange={handleFileChange}
        />
        <button onClick={handleUpload} disabled={loading}>
          {loading ? "Analyzing..." : "Analyze Video"}
        </button>
      </div>

      {previewURL && (
        <div className="video-card">
          <h2>Original Video</h2>
          <video src={previewURL} controls width="100%" />
        </div>
      )}

      {loading && (
        <div className="loading-box">
          <div className="spinner"></div>
          <p>Processing pose detection...</p>
        </div>
      )}

      {result?.video_url && (
        <div className="video-card">
          <h2>🦴 Pose Visualization</h2>
          <video src={result.video_url} controls width="100%" />
        </div>
      )}

      {result && (
        <div className="results-card">
          <h2>Analysis Results</h2>

          <div className="angles-grid">
            {["knee","hip","elbow","ankle","back"].map((key) => {
              const value = result.angles?.[key];
              const ok = isInRange(key, value);

              return (
                <div
                  className={`angle-box ${ok ? "good" : "bad"}`}
                  key={key}
                >
                  <span>{key.toUpperCase()}</span>
                  <strong>{value ?? "--"}°</strong>
                  <small>{ok ? "GOOD" : "ADJUST"}</small>
                </div>
              );
            })}
          </div>

          <h3>Suggestions</h3>
          <ul>
            {result.suggestions?.map((tip, i) => (
              <li key={i}>{tip}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

export default App;