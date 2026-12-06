import { Link, Navigate, Route, Routes } from "react-router-dom";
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
import LeakTrace from "./pages/proctor/LeakTrace";
import Metrics from "./pages/proctor/Metrics";
import ReviewQueue from "./pages/proctor/ReviewQueue";
import StaffLogin from "./pages/StaffLogin";

function Home() {
  return (
    <div className="center-shell">
      <Brand />
      <div className="hero">
        <h1>Thi trực tuyến, giám sát minh bạch</h1>
        <p>Hệ thống chỉ <b>hỗ trợ</b> giám thị phát hiện bất thường — giám thị luôn là người kết luận cuối cùng.
          Video và âm thanh không rời máy thí sinh.</p>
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
          <b>Giám thị / Quản trị</b>
          <span>Theo dõi phiên thi trực tiếp, rà soát cờ, quản lý kỳ thi và tính năng AI.</span>
          <span className="go">Đăng nhập <Icon name="arrowRight" size={15} /></span>
        </Link>
      </div>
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
      <Route path="/admin" element={<AdminPage />} />
      <Route path="/proctor" element={<Dashboard />} />
      <Route path="/proctor/attempt/:id" element={<AttemptDetail />} />
      <Route path="/proctor/review" element={<ReviewQueue />} />
      <Route path="/proctor/metrics" element={<Metrics />} />
      <Route path="/proctor/collusion" element={<Collusion />} />
      <Route path="/proctor/leak" element={<LeakTrace />} />
      <Route path="*" element={<Navigate to="/" />} />
    </Routes>
  );
}
