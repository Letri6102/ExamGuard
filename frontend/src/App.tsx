import { useEffect, useState } from "react";
import { Link, Navigate, Route, Routes } from "react-router-dom";
import { api } from "./api";
import Icon from "./components/Icon";
import { Brand } from "./components/Layout";
import AdminPage from "./pages/admin/AdminPage";
import CandidateLogin from "./pages/candidate/CandidateLogin";
import Done from "./pages/candidate/Done";
import FaceRegCallback from "./pages/candidate/FaceRegCallback";
import Precheck from "./pages/candidate/Precheck";
import QuickLogin from "./pages/candidate/QuickLogin";
import TakeExam from "./pages/candidate/TakeExam";
import AttemptDetail from "./pages/proctor/AttemptDetail";
import Collusion from "./pages/proctor/Collusion";
import Dashboard from "./pages/proctor/Dashboard";
import EvidenceCandidate from "./pages/proctor/evidence/EvidenceCandidate";
import EvidenceCandidates from "./pages/proctor/evidence/EvidenceCandidates";
import EvidenceExams from "./pages/proctor/evidence/EvidenceExams";
import LeakTrace from "./pages/proctor/LeakTrace";
import Metrics from "./pages/proctor/Metrics";
import ReviewQueue from "./pages/proctor/ReviewQueue";
import StaffLogin from "./pages/StaffLogin";
import StaffQuick from "./pages/StaffQuick";
import CameraTest from "./pages/test/CameraTest";

function Home() {
  // Lối tắt chỉ hiện khi server bật DEV_QUICK_LOGIN. Tắt cờ là chúng biến mất và các route kia trả 404.
  const [dev, setDev] = useState(false);
  useEffect(() => {
    api(null, "/api/auth/dev-status")
      .then((r) => setDev(!!r.quick_login))
      .catch(() => setDev(false));
  }, []);
  return (
    <div className="center-shell">
      <Brand />
      <div className="hero">
        <h1>Thi trực tuyến, giám sát minh bạch</h1>
        <p>Hệ thống chỉ <b>hỗ trợ</b> giám thị phát hiện bất thường — giám thị luôn là người kết luận cuối cùng.
          Hình và tiếng không truyền liên tục: clip ngắn chỉ được gửi quanh lúc có dấu hiệu bất thường, sau khi thí sinh đồng ý.</p>
      </div>
      <div className="role-cards">
        <Link to="/exam/login" className="role-card">
          <span className="stat-icon"><Icon name="user" /></span>
          <b>Thí sinh vào thi</b>
          <span>Đăng nhập bằng mã kỳ thi, số báo danh và mã dự thi trên giấy báo.</span>
          <span className="go">Vào phòng thi <Icon name="arrowRight" size={15} /></span>
        </Link>
        <Link to="/staff/login" className="role-card">
          <span className="stat-icon"><Icon name="shield" /></span>
          <b>Cán bộ coi thi</b>
          <span>Quản lý kỳ thi và tính năng AI, theo dõi trực tiếp, rà soát cờ và xem lại bằng chứng.</span>
          <span className="go">Đăng nhập <Icon name="arrowRight" size={15} /></span>
        </Link>
      </div>
      {dev && (
        <div className="card" style={{ width: "100%", maxWidth: 720, marginTop: 18 }}>
          <h2>Vào nhanh — bỏ qua đăng nhập</h2>
          <p className="muted">Đang bật mặc định cho tiện thử. Chạy server với <code>DEV_QUICK_LOGIN=0</code> là các
            lối tắt này biến mất và server trả 404.</p>
          <div className="cluster">
            <Link to="/exam/quick"><button className="secondary">Thí sinh SV001</button></Link>
            <Link to="/staff/quick?role=proctor"><button className="secondary">Giám thị</button></Link>
            <Link to="/staff/quick?role=admin"><button className="secondary">Quản trị</button></Link>
            <Link to="/test/camera"><button className="secondary"><Icon name="camera" size={16} />Thử camera</button></Link>
          </div>
        </div>
      )}
    </div>
  );
}

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<Home />} />
      <Route path="/exam/login" element={<CandidateLogin />} />
      <Route path="/exam/quick" element={<QuickLogin />} />
      <Route path="/exam/check" element={<Precheck />} />
      <Route path="/exam/facereg-callback" element={<FaceRegCallback />} />
      <Route path="/exam/take" element={<TakeExam />} />
      <Route path="/exam/done" element={<Done />} />
      <Route path="/staff/login" element={<StaffLogin />} />
      <Route path="/staff/quick" element={<StaffQuick />} />
      <Route path="/test/camera" element={<CameraTest />} />
      <Route path="/admin" element={<AdminPage />} />
      <Route path="/proctor" element={<Dashboard />} />
      <Route path="/proctor/attempt/:id" element={<AttemptDetail />} />
      <Route path="/proctor/review" element={<ReviewQueue />} />
      <Route path="/proctor/evidence" element={<EvidenceExams />} />
      <Route path="/proctor/evidence/:examId" element={<EvidenceCandidates />} />
      <Route path="/proctor/evidence/:examId/:attemptId" element={<EvidenceCandidate />} />
      <Route path="/proctor/metrics" element={<Metrics />} />
      <Route path="/proctor/collusion" element={<Collusion />} />
      <Route path="/proctor/leak" element={<LeakTrace />} />
      <Route path="*" element={<Navigate to="/" />} />
    </Routes>
  );
}
