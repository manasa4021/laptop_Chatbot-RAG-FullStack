import React, { useState, useEffect } from "react";
import { uploadManual, getManuals, deleteManual, viewManual } from "../api";
import { useNavigate } from "react-router-dom";

export default function AdminPage() {
  const nav = useNavigate();

  // Admin provides text inputs (not dropdowns)
  const [brand, setBrand] = useState("");
  const [model, setModel] = useState("");
  const [category, setCategory] = useState("");
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [manuals, setManuals] = useState([]);
  const [message, setMessage] = useState("");

  useEffect(() => {
    loadManuals();
  }, []);

  async function loadManuals() {
    try {
      const data = await getManuals();
      setManuals(data);
    } catch (err) {
      console.error(err);
      setMessage("Error loading manuals: " + err.message);
    }
  }

  async function handleUpload(e) {
    e.preventDefault();
    if (!file) {
      setMessage("Please select a PDF to upload.");
      return;
    }
    if (!brand.trim() || !model.trim() || !category.trim()) {
      setMessage("Please provide brand, model and category.");
      return;
    }
    setLoading(true);
    setMessage("");
    try {
      const result = await uploadManual({ file, brand_name: brand.trim(), model_name: model.trim(), category: category.trim() });
      setMessage("Upload successful: " + (result?.message || result?.filename || "OK"));
      // refresh manuals list
      await loadManuals();
      // clear inputs?
      setFile(null);
      setBrand("");
      setModel("");
      setCategory("");
    } catch (err) {
      console.error(err);
      setMessage("Upload failed: " + err.message);
    } finally {
      setLoading(false);
    }
  }


  function parseManualKey(key) {
  const parts = key.split("_");
  return {
    brand: parts[0],
    model: parts.slice(1, parts.length - 1).join(" "),
    category: parts[parts.length - 1]
  };
}



  async function handleView(manualKey) {
    const { brand, model, category } = parseManualKey(manualKey);

    try {
      const res = await viewManual({
        brand_name: brand,
        model_name: model,
        category: category
      });

      // Open PDF in a new browser tab
      if (res.pdf_url) {
        window.open(res.pdf_url, "_blank", "noopener,noreferrer");
      } else {
        setMessage("PDF link not available.");
      }
    } catch (err) {
      console.error(err);
      setMessage("View failed: " + err.message);
    }
  }





  async function handleDelete(manualKey) {
    const { brand, model, category } = parseManualKey(manualKey);

    const ok = window.confirm(
      `Delete manual?\n\nBrand: ${brand}\nModel: ${model}\nCategory: ${category}\n\nThis will permanently delete:\n• PDF\n• Images\n• Embeddings`
    );

    if (!ok) return;

    setLoading(true);
    setMessage("");

    try {
      const res = await deleteManual({
        brand_name: brand,
        model_name: model,
        category: category,
      });

      setMessage(res.message || "Manual deleted successfully");
      await loadManuals();
    } catch (err) {
      console.error(err);
      setMessage("Delete failed: " + err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div>
      <div className="welcome-banner">
        <p>🛠️ Admin Dashboard</p>
      </div>

      <div className="container">
        <div style={{ paddingBottom: "20px" }}>
          <button className="back-btn" onClick={() => nav("/")}>← Back</button>
        </div>


        <section style={{ background: "rgba(255,255,255,0.9)", borderRadius: 12, padding: 20 }}>
          <h2>Upload Manual (PDF)</h2>
          <form onSubmit={handleUpload}>
            <div style={{ display: "flex", gap: 12, flexWrap: "wrap", marginBottom: 12 }}>
              <div style={{ minWidth: 220 }}>
                <label>Brand</label><br />
                <input type="text" value={brand} onChange={(e) => setBrand(e.target.value)} placeholder="e.g., HP" />
              </div>

              <div style={{ minWidth: 220 }}>
                <label>Model</label><br />
                <input type="text" value={model} onChange={(e) => setModel(e.target.value)} placeholder="e.g., Pavilion X360" />
              </div>

              <div style={{ minWidth: 220 }}>
                <label>Category</label><br />
                <input type="text" value={category} onChange={(e) => setCategory(e.target.value)} placeholder="e.g., Laptop" />
              </div>

              <div style={{ minWidth: 220 }}>
                <label>Manual (PDF)</label><br />
                <input type="file" accept=".pdf" onChange={(e) => setFile(e.target.files?.[0] || null)} />
              </div>
            </div>

            <div style={{ marginTop: 12 }}>
              <button className="search-btn" type="submit" disabled={loading}>
                {loading ? "Uploading..." : "Upload Manual"}
              </button>
            </div>
          </form>

          {message && <p style={{ marginTop: 12 }}>{message}</p>}
        </section>

        <section style={{ marginTop: 24}}>
          <h2>Available Manuals</h2>
          <div style={{ background: "rgba(255,255,255,0.9)", padding: 12, borderRadius: 8 }}>
            {manuals?.length ? (
              // <ul>
              //   {manuals.map((m, i) => (
              //     <li key={i}>{m}</li>
              //   ))}
              // </ul>
              <ul style={{ listStyle: "none", padding: 0 }}>
                {manuals.map((m, i) => {
                  const parsed = parseManualKey(m);

                  return (
                    <li
                      key={i}
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        padding: "8px 10px",
                        marginBottom: 6,
                        background: "#f9f9f9",
                        borderRadius: 6,
                        fontSize: 20,
                      }}
                    >
                      <span>
                        <strong>{parsed.brand.toUpperCase()}</strong> – {parsed.model} ({parsed.category})
                      </span>

                      <div style={{ display: "flex", gap: 25 }}>
                        <button
                          onClick={() => handleView(m)}
                          disabled={loading}
                          style={{
                            background: "#4CAF50",
                            color: "#fff",
                            border: "none",
                            padding: "6px 10px",
                            borderRadius: 6,
                            cursor: "pointer",
                            fontSize: 20,
                          }}
                        >
                          View
                        </button>

                        <button
                          onClick={() => handleDelete(m)}
                          disabled={loading}
                          style={{
                            background: "#e71923",
                            color: "#fff",
                            border: "none",
                            padding: "6px 10px",
                            borderRadius: 6,
                            cursor: "pointer",
                            fontSize: 20,
                          }}
                        >
                          Delete
                        </button>
                      </div>

                    </li>
                  );
                })}
              </ul>

            ) : (
              <p>No manuals found. Upload a manual to populate the list.</p>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}










