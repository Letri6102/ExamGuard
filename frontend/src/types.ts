/** Kiểu dữ liệu các API chính (khớp với backend/app/routers/*). Chỉ khai báo trường giao diện dùng. */

export type Staff = { id: number; username: string; role: "admin" | "proctor"; full_name: string };

/** GET /api/proctor/exams */
export type ExamSummary = { id: number; code: string; title: string; status: string; attempts: number; in_progress: number };

/** GET /api/proctor/exams/{id}/attempts */
export type AttemptRow = {
  id: number; full_name: string; candidate_code: string; pseudonym: string; status: string;
  risk: number; peak: number; open_flags: number; flagged: boolean; tier: string; facereg_status: string | null;
  last_seen: number | null; review_sample: boolean;
};

/** GET /api/admin/exams */
export type AdminExam = {
  id: number; code: string; title: string; duration_minutes: number; per_question_seconds: number | null;
  shuffle_questions: boolean; shuffle_options: boolean; use_variants: boolean; allow_back: boolean; require_facereg: boolean; open_join: boolean;
  status: "draft" | "open" | "closed"; ai_features: Record<string, boolean>; question_ids: number[]; registrations: number;
};

/** GET /api/admin/questions */
export type Question = {
  id: number; bank: string; type: "single" | "multi" | "essay" | "numeric"; stem: string; variants: string[];
  options: { id: string; text: string }[]; answer: unknown; difficulty: number; expected_seconds: number; points: number;
};

/** GET /api/admin/exams/{id}/candidates */
export type Registration = {
  registration_id: number; code: string; full_name: string; email: string; access_code: string;
  attempt: { id: number; status: string; score: number | null } | null;
};
