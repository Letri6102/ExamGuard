import Icon from "../../components/Icon";
import { CenterLayout } from "../../components/Layout";

export default function Done() {
  return (
    <CenterLayout>
      <div className="card" style={{ textAlign: "center" }}>
        <div className="result-icon ok"><Icon name="check" size={28} /></div>
        <h2>Đã nộp bài</h2>
        <p className="lead">Bài làm của bạn đã được ghi nhận. Camera và micro đã tắt. Bạn có thể đóng trang này.</p>
      </div>
    </CenterLayout>
  );
}
