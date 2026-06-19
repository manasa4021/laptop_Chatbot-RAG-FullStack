import React from "react";
import { Routes, Route } from "react-router-dom";
import Landing from "./pages/Landing";
import AdminPage from "./pages/AdminPage";
import UserChatPage from "./pages/UserChatPage";

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<Landing />} />
      <Route path="/admin" element={<AdminPage />} />
      <Route path="/user" element={<UserChatPage />} />
      {/* If you want a 404 route you can add one */}
    </Routes>
  );
}
