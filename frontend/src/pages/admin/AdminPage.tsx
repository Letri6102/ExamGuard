import { useState } from "react";
import { StaffLayout } from "../../components/Layout";
import { Tabs } from "../../components/ui";
import Audit from "./Audit";
import Exams from "./Exams";
import Questions from "./Questions";
import Users from "./Users";

type Tab = "exams" | "questions" | "users" | "audit";
const TABS: { key: Tab; label: string; icon: "calendar" | "book" | "users" | "list" }[] = [
  { key: "exams", label: "Kỳ thi & thí sinh", icon: "calendar" },
  { key: "questions", label: "Ngân hàng câu hỏi", icon: "book" },
  { key: "users", label: "Tài khoản", icon: "users" },
  { key: "audit", label: "Nhật ký", icon: "list" },
];

export default function AdminPage() {
  const [tab, setTab] = useState<Tab>("exams");
  return (
    <StaffLayout adminOnly title="Quản trị" subtitle="Tạo kỳ thi, chọn tính năng AI giám sát, quản lý đề, thí sinh và tài khoản.">
      <Tabs tabs={TABS} active={tab} onChange={setTab} />
      {tab === "exams" && <Exams />}
      {tab === "questions" && <Questions />}
      {tab === "users" && <Users />}
      {tab === "audit" && <Audit />}
    </StaffLayout>
  );
}
