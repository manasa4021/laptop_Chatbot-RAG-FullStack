import React from "react";
import { useNavigate } from "react-router-dom";

export default function Landing() {
  const nav = useNavigate();

  return (
    <div>
      <div className="welcome-banner">
        <p>👋 Welcome! Choose your interface</p>
      </div>

      <div style={{ padding: 40, textAlign: "center" }}>
        <h1 style={{ fontSize: 36, color: "#663399", marginBottom: 24 }}>Customer Support Chatbot</h1>

        <div className="robot-section" style={{ textAlign: "center" }}>
            <img src="/src/assets/robot.png" alt="Chatbot Robot" className="robot-image" />
        </div>

        <div style={{ display: "flex", gap: 20, justifyContent: "center", marginTop: 20 }}>
          <button className="search-btn" style={{ padding: "18px 40px" }} onClick={() => nav("/user")}>
            User
          </button>
          <button className="search-btn" style={{ background: "#FF8C00" }} onClick={() => nav("/admin")}>
            Admin
          </button>
        </div>
      </div>
    </div>
  );
}
