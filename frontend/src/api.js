const BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000";

/**
 * Upload manual (multipart/form-data)
 */
export async function uploadManual({ file, brand_name, model_name, category }) {
  const fd = new FormData();
  fd.append("file", file);
  fd.append("brand_name", brand_name);
  fd.append("model_name", model_name);
  fd.append("category", category);

  const res = await fetch(`${BASE}/api/v1/upload-manual`, {
    method: "POST",
    body: fd,
  });

  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`Upload failed: ${res.status} ${txt}`);
  }
  return res.json();
}

export async function getManuals() {
  const res = await fetch(`${BASE}/api/v1/manuals`);
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`Failed to fetch manuals: ${res.status} ${txt}`);
  }
  return res.json();
}

/**
 * Query the RAG system using your QueryRequest model shape.
 * message -> query, optional filters: manual_filter, brand_filter, model_filter, category, top_k, include_images
 */
export async function queryManuals({ message, manual_filter = null, brand_filter = null, model_filter = null, category = null, top_k = 15, include_images = true }) {
  const payload = {
    query: message,
    manual_filter,
    brand_filter,
    model_filter,
    category,
    top_k,
    include_images,
  };

  const res = await fetch(`${BASE}/api/v1/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`Query failed: ${res.status} ${txt}`);
  }
  return res.json();
}

/**
 * Recommend videos (Form data) — uses product_name & optional user_query
 * We'll pass product_name from the user-selected brand/model or a free string.
 */
export async function recommendVideos({ product_name }) {
  const fd = new FormData();
  fd.append("product_name", product_name);


  const res = await fetch(`${BASE}/api/v1/recommend-videos`, {
    method: "POST",
    body: fd,
  });

  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`Recommend videos failed: ${res.status} ${txt}`);
  }
  return res.json();
}



export async function viewManual({ brand_name, model_name, category }) {
  const params = new URLSearchParams({
    brand_name,
    model_name,
    category
  });

  const res = await fetch(`${BASE}/api/v1/manual/view?${params.toString()}`, {
    method: "GET"
  });

  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`View failed: ${res.status} ${txt}`);
  }

  return res.json();
}






export async function deleteManual({ brand_name, model_name, category }) {
  const formData = new FormData();
  formData.append("brand_name", brand_name);
  formData.append("model_name", model_name);
  formData.append("category", category);

  const res = await fetch(`${BASE}/api/v1/manual/delete`, {
    method: "POST",
    body: formData
  });

  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`Delete Failed: ${res.status} ${txt}`);
  }

  return res.json();
}