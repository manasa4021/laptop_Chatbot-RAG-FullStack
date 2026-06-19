
import React, { useState, useEffect } from "react";
import { queryManuals, recommendVideos, getManuals } from "../api";
import { useNavigate } from "react-router-dom";

const STATIC_BRANDS = ["HP","MSI", "Dell", "Lenovo", "Acer", "Samsung","ASUS"];
const STATIC_MODELS = {
  HP: ["Pavilion", "15-bs000", "ZHAN","EliteBook"],
  MSI: ["Modern-15-A10M","Prestige-14-A12SC","Summit-E13-AI-EVO-A1MTG"],
  Dell: ["Inspiron", "Alienware","ProMax","EPS-13"],
  Lenovo: ["E41-55", "IdeaPad500","IdeaPad720", "ThinkPadX1CarbonGen2", "ThinkVision","E41-35"],
  Acer: ["Aspire", "ChromeBook","Extensa","Nitro","Predator","Swift","Swift-Air-16","SwiftLite16","Travelmate"],
  Samsung: ["GalaxyBook5","ChromeBookug","ChromeBook-GO"],
  ASUS: ["Vivobook-GO-14"],
};
const STATIC_CATEGORIES = ["Laptop", "Smartphone", "Tablet", "Camera", "Wearable"];



export default function UserChatPage() {
  const nav = useNavigate();

  // LEFT SIDEBAR filters (user chooses)
  // const [manualFilter, setManualFilter] = useState(null); // optional manual filename
  const [brandFilter, setBrandFilter] = useState(STATIC_BRANDS[0]);
  const [modelFilter, setModelFilter] = useState(STATIC_MODELS[STATIC_BRANDS[0]][0]);
  const [categoryFilter, setCategoryFilter] = useState(STATIC_CATEGORIES[0]);

  // page state
  const [userInput, setUserInput] = useState("");
  const [chatHistory, setChatHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [videoResults, setVideoResults] = useState(null);
  const [availableManuals, setAvailableManuals] = useState([]);
  const [retrievedImages, setRetrievedImages] = useState([]);
  const [uploadedImage, setUploadedImage] = useState(null);


  useEffect(() => {
    // when brand changes, update model
    setModelFilter(STATIC_MODELS[brandFilter] ? STATIC_MODELS[brandFilter][0] : "");
  }, [brandFilter]);

  useEffect(() => {
    // fetch available manual filenames to optionally populate manualFilter dropdown
    (async () => {
      try {
        const m = await getManuals();
        setAvailableManuals(m || []);
      } catch (err) {
        console.warn("Could not load manuals:", err);
      }
    })();
  }, []);


  function handleImageUpload(e) {
    const file = e.target.files[0];
    if (!file) return;

    // Optional: basic validation
    if (!file.type.startsWith("image/")) {
      alert("Please upload an image file");
      return;
    }

    setUploadedImage(file);
  }

  function removeUploadedImage() {
    setUploadedImage(null);
  }


  async function handleSearch() {
    if (!userInput.trim() && !uploadedImage) return;

    setLoading(true);

    const question = userInput.trim();

    setChatHistory(h => [
      ...h,
      { role: "user", text: question || "🖼️ Image uploaded" }
    ]);

    setUserInput("");

    try {
      let resp;

      // 🖼️ IMAGE + TEXT QUERY
      if (uploadedImage) {
        const formData = new FormData();
        formData.append("image", uploadedImage);
        if (question) formData.append("user_prompt", question);
        if (brandFilter) formData.append("brand_filter", brandFilter);
        if (modelFilter) formData.append("model_filter", modelFilter);
        formData.append("top_k", 5);

        resp = await fetch("http://127.0.0.1:8000/query/image", {
          method: "POST",
          body: formData,
        }).then(r => r.json());

        setUploadedImage(null); // clear after send
      }

      // 📝 TEXT-ONLY QUERY
      else {
        resp = await queryManuals({
          message: question,
          brand_filter: brandFilter || null,
          model_filter: modelFilter || null,
          category: categoryFilter || null,
          top_k: 5,
          include_images: true
        });
      }

    const answerText = resp?.answer || "No answer generated.";
    setChatHistory(h => [...h, { role: "agent", text: answerText }]);
    setRetrievedImages(resp?.context?.image_captions || []);

  } catch (err) {
    setChatHistory(h => [
      ...h,
      { role: "agent", text: "Error: " + err.message }
    ]);
  } finally {
    setLoading(false);
  }
}


  async function handleRecommendVideos() {
    // Recommend videos — prefer using brand+model as product name
    const productName = `${brandFilter} ${modelFilter}`.trim();
    if (!productName) {
      alert("Please select brand and model for video recommendations.");
      return;
    }
    setLoading(true);
    try {
      const resp = await recommendVideos({ product_name: productName, user_query: "" });
      setVideoResults(resp.results || resp);
    } catch (err) {
      console.error(err);
      alert("Error fetching video recommendations: " + err.message);
    } finally {
      setLoading(false);
    }
  }

  function getRenderableImageUrl(url) {
    if (!url) return "";

    // Handle Google Drive "file/d/ID" links
    const match = url.match(/\/d\/([^/]+)/);
    if (match && match[1]) {
      return `https://drive.google.com/uc?id=${match[1]}`;
    }

    // Handle ?id=ID links
    const idMatch = url.match(/[?&]id=([^&]+)/);
    if (idMatch && idMatch[1]) {
      return `https://drive.google.com/uc?id=${idMatch[1]}`;
    }

    // Already a direct image URL
    return url;
  }


  return (
    <div>
      <div className="welcome-banner">
        <h2>Customer Support Chatbot</h2>
      </div>

      <div className="container" style={{ display: "flex", gap: 40 }}>
        <div style={{ paddingBottom: "20px" }}>
          <button className="back-btn" onClick={() => nav("/")}>← Back</button>
        </div>

        {/* LEFT SIDEBAR: filters */}
        <aside style={{
          width: 320, /*270 */
          background: "rgba(255,255,255,0.9)",
          borderRadius: 12,
          padding: 16,
          height: "fit-content"
        }}>
          <h3 style={{ marginBottom: 8 }}>Filters</h3>

          {/* <label style={{ fontSize: 13, color: "#666" }}>Manual</label><br />
          <select value={manualFilter || ""} onChange={(e) => setManualFilter(e.target.value || null)} style={{ width: "100%", marginBottom: 10 }}>
            <option value="">-- (all manuals) --</option>
            {availableManuals.map((m, i) => <option key={i} value={m}>{m}</option>)}
          </select> */}

          <label style={{ fontSize: 13, color: "#666" }}>Brand</label><br />
          <select value={brandFilter} onChange={(e) => setBrandFilter(e.target.value)} style={{ width: "100%", marginBottom: 10 }}>
            {STATIC_BRANDS.map(b => <option key={b} value={b}>{b}</option>)}
          </select>

          <label style={{ fontSize: 13, color: "#666" }}>Model</label><br />
          <select value={modelFilter} onChange={(e) => setModelFilter(e.target.value)} style={{ width: "100%", marginBottom: 10 }}>
            {(STATIC_MODELS[brandFilter] || []).map(m => <option key={m} value={m}>{m}</option>)}
          </select>

          <label style={{ fontSize: 13, color: "#666" }}>Category</label><br />
          <select value={categoryFilter} onChange={(e) => setCategoryFilter(e.target.value)} style={{ width: "100%", marginBottom: 10 }}>
            {STATIC_CATEGORIES.map(c => <option key={c} value={c}>{c}</option>)}
          </select>

          <div style={{ marginTop: 8 }}>
            <button className="search-btn" onClick={() => { /* apply filters - UI already uses them */ }} style={{ width: "100%" }}>
              Apply Filters
            </button>
          </div>

          {/* MOVED: YouTube recommendations placed under filters in the left sidebar */}
          <div className="youtube-section" style={{ marginTop: 30, borderTop: "1px solid rgba(0,0,0,0.1)", paddingTop: 12 }}>
            {/* <span>
              <h2>
                <img src="/src/assets/youtube.png" className="youtube-icon" alt="Laptop" />
                Need Help? 
              </h2>
            </span>
            <h4 style={{ margin: 0, fontSize: 14 }}>Tutorial Videos</h4>
            <p style={{ fontSize: 12, color: "#666", marginTop: 6 }}>Get recommended tutorials for the selected product.</p> */}

            <div className="youtube-header">
              <img src="/src/assets/youtube.png" className="youtube-icon" alt="YouTube" />
              <div>
                <h2 style={{ margin: 0 }}>Need Help?</h2>
                <p style={{ margin: 0, fontSize: 13, fontWeight: 600 }}>
                  Tutorial Videos
                </p>
              </div>
            </div>


            <div style={{ display: "flex", gap: 8, justifyContent: "center", marginTop: 8 }}>
              <button
                className="youtube-btn"
                onClick={handleRecommendVideos}
                disabled={loading}
                style={{
                  width: "100%",
                  display: "flex",
                  alignItems: "center",
                  // gap: 8,
                  padding: "10px 12px",
                  fontSize: 14
                  // borderRadius: 8,
                  // background: "#ff3333",
                  // color: "#fff",
                  // border: "none",
                  // cursor: "pointer",
                  // fontWeight: 600
                }}
              >
                {/* ▶ Watch for {brandFilter} {modelFilter} */}
                ▶ Watch
              </button>
            </div>

            {/* Beautified results: card list */}
            {videoResults ? (
              Array.isArray(videoResults) && videoResults.length ? (
                <div style={{ marginTop: 12, display: "grid", gap: 10 }}>
                  {videoResults.map((v, i) => {
                    const url = v.url || v.link || v.videoUrl || "#";
                    const thumb =
                      v.thumbnail || v.thumbnailUrl || v.thumbnail_url || (v.thumbnails && v.thumbnails[0] && v.thumbnails[0].url) || null;
                    const title = v.title || v.name || "Untitled video";
                    const channel = v.channel || v.author || v.channelName || "";
                    const duration = v.duration || v.length || "";
                    const desc = (v.description || v.snippet || "").toString().slice(0, 140);

                    return (
                      <a
                        key={i}
                        href={url}
                        target="_blank"
                        rel="noreferrer"
                        style={{
                          display: "flex",
                          gap: 10,
                          alignItems: "flex-start",
                          textDecoration: "none",
                          color: "inherit",
                          background: "rgba(255,255,255,0.98)",
                          padding: 8,
                          borderRadius: 8,
                          boxShadow: "0 1px 3px rgba(0,0,0,0.06)"
                        }}
                      >
                        <div style={{ width: 140, flexShrink: 0 }}>
                          {thumb ? (
                            <img
                              src={thumb}
                              alt={title}
                              style={{ width: "100%", height: 68, objectFit: "cover", borderRadius: 6 }}
                            />
                          ) : (
                            <div
                              style={{
                                width: "100%",
                                height: 68,
                                borderRadius: 6,
                                background: "#f0f0f0",
                                display: "flex",
                                alignItems: "center",
                                justifyContent: "center",
                                color: "#888",
                                fontSize: 12
                              }}
                            >
                              No thumbnail
                            </div>
                          )}
                        </div>

                        <div style={{ flex: 1 }}>
                          <div style={{ display: "flex", justifyContent: "space-between", gap: 8 }}>
                            <div
                              style={{
                                fontSize: 14,
                                fontWeight: 700,
                                lineHeight: "1.3",
                                color: "#111",
                                display: "-webkit-box",
                                WebkitLineClamp: 2,
                                WebkitBoxOrient: "vertical",
                                overflow: "hidden"
                              }}
                            >
                              {title}
                            </div>
                            {/* <div style={{ fontSize: 14, fontWeight: 700, lineHeight: "1.2", color: "#111" }}>{title}</div> */}
                            {duration && <div style={{ fontSize: 12, color: "#666" }}>{duration}</div>}
                          </div>
                          <div style={{ fontSize: 12, color: "#666", marginTop: 6 }}>
                            {channel && <span style={{ fontWeight: 600 }}>{channel}</span>}
                            {channel && desc ? <span style={{ margin: "0 6px", color: "#ccc" }}>•</span> : null}
                            <span>{desc}</span>
                          </div>
                        </div>
                      </a>
                    );
                  })}
                </div>
              ) : (
                <p style={{ fontSize: 13, marginTop: 10, color: "#666" }}>No recommendations returned.</p>
              )
            ) : null}
          </div>
        </aside>

        {/* MAIN CHAT AREA */}
        <main style={{ flex: 1 }}>
          {/* <div className="robot-section" style={{ textAlign: "center" }}>
            <img src="/src/assets/robot.png" alt="Chatbot Robot" className="robot-image" />
          </div> */}

          {/* <section className="title-section">
            <h1> Customer Support Chatbot </h1>
          </section> */}

          <section className="search-section">
            <div style={{ display: "flex", alignItems: "center", gap: 20, justifyContent: "center"}}>
              <img src="/src/assets/robot-chat.png" alt="Chatbot Robot" className="robot-image-user-page" />
              <div style={{ textAlign: "center" }}>
                <h2>Ask a Question</h2>
                <p style={{ marginTop: 6 }}>Type your query below and get instant answers (filtered by your selections)</p>
              </div>
            </div>

            <div className="search-box with-image">
              {/* Image upload icon */}
              <label className="image-upload-btn">
                📷⬆️
                <input
                  type="file"
                  accept="image/*"
                  onChange={handleImageUpload}
                  hidden
                />
              </label>

              <input
                type="text"
                id="userInput"
                placeholder="Type your question here..."
                value={userInput}
                onChange={(e) => setUserInput(e.target.value)}
                onKeyDown={(e) => { if (e.key === "Enter") handleSearch(); }}
              />

              <button className="search-btn" onClick={handleSearch} disabled={loading}>
                {loading ? "Thinking..." : "Search"}
              </button>
            </div>

            {uploadedImage && (
              <div className="uploaded-image-preview">
                <span>{uploadedImage.name}</span>
                <button onClick={removeUploadedImage}>✖</button>
              </div>
            )}


           </section>

          <section style={{ marginTop: 20 }}>
            <div style={{ background: "rgba(255,255,255,0.9)", padding: 16, borderRadius: 12 }}>
              <h3>Chat</h3>
              <div style={{ maxHeight: 300, overflow: "auto", padding: 8 }}>
                {chatHistory.length === 0 && <p>No messages yet — ask a question above.</p>}
                {chatHistory.map((m, i) => (
                  <div key={i} style={{ marginBottom: 10 }}>
                    <div style={{ fontSize: 12, color: "#666" }}>{m.role === "user" ? "You" : "Bot"}</div>
                    <div style={{ background: m.role === "user" ? "#e8f0ff" : "#f1f6ff", padding: 10, borderRadius: 8 }}>
                      {m.text}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </section>


        {retrievedImages.length > 0 && (
          <section style={{ marginTop: 24 }}>
            <div
              style={{
                background: "rgba(255,255,255,0.95)",
                padding: 16,
                borderRadius: 12,
                boxShadow: "0 4px 12px rgba(0,0,0,0.08)"
              }}
            >
              <h3 style={{ marginBottom: 12 }}>
                📸 Relevant Images from Manuals
              </h3>

              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(auto-fill, minmax(220px, 1fr))",
                  gap: 16
                }}
              >
                {retrievedImages.map((img, idx) => (
                  <div
                    
                    key={idx}
                    style={{
                      background: "#fff",
                      borderRadius: 10,
                      overflow: "hidden",
                      boxShadow: "0 2px 8px rgba(0,0,0,0.08)"
                    }}
                  >
                    <img
                      src={`http://127.0.0.1:8000/api/v1/image-proxy?url=${encodeURIComponent(
                        getRenderableImageUrl(img.drive_file_url)
                      )}`}
                      alt={img.image_caption}
                      style={{
                        width: "100%",
                        height: 160,
                        objectFit: "contain",
                        background: "#f7f7f7"
                      }}
                    />



                    <div style={{ padding: 10 }}>
                      {/* <div style={{ fontSize: 13, fontWeight: 600 }}>
                        Page {img.page_number} • {img.manual_name}
                      </div> */}

                      { <div style={{ fontSize: 12, color: "#555", marginTop: 6 }}>
                        {img.image_caption}
                      </div> }

                      {/* <div style={{ fontSize: 11, color: "#888", marginTop: 6 }}>
                        Similarity: {img.similarity_score}
                      </div> */}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </section>
        )}

          {/* YouTube section removed from main - it's now in the left sidebar */}

        </main>
      </div>

      <div className="floating-gadgets">
        {/* <img src="/src/assets/laptop.png" className="gadget laptop" alt="Laptop" /> */}
        {/* <img src="/src/assets/headphones.png" className="gadget headphones" alt="Headphones" /> */}
        {/* <img src="/src/assets/smartphone.png" className="gadget smartphone" alt="Smartphone" /> */}
        {/* <img src="/src/assets/tablet.png" className="gadget tablet" alt="Tablet" /> */}
        {/* <img src="/src/assets/camera.png" className="gadget camera" alt="Camera" /> */}
        {/* <img src="/src/assets/smartwatch.png" className="gadget smartwatch" alt="Smartwatch" /> */}
      </div>
    </div>
  );
}