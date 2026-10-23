from canfl import show


def test_s07b_rows_match_the_step_record():
    # 跟 docs/steps/S07b-teacher.md 的總表對得上
    s07, s07b = show.load_results("s07-results.json"), show.load_results("s07b-results.json")
    rows = {r[0]: r for r in show.s07b_rows(s07, s07b)}
    _, f1, _, _, gear, rpm, unlabeled = rows["T2 每個通道共用分類頭"]
    assert (round(f1, 3), round(gear, 3), round(rpm, 3), unlabeled) == (0.993, 0.990, 0.967, False)
    _, _, fpr, macro, _, _, unlabeled = rows["T3 訊息數＋高斯異常偵測"]
    assert (round(fpr, 4), macro, unlabeled) == (0.0036, None, True)


def test_heat_color_saturates_at_8_messages():
    assert show.heat_color(0) == "#26262c"
    assert show.heat_color(8) == show.heat_color(40) == "#ff6040"


def test_first_injection_returns_the_rows_around_it(tmp_path):
    lines = [f"{i}.0,0316,8,00,00,00,00,00,00,00,00,R" for i in range(10)]
    lines.insert(7, "7.5,043f,2,01,45,T")  # DLC 2：欄數比較少，旗標還是最後一欄
    path = tmp_path / "attack.csv"
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode())  # 跟原始檔一樣用 CRLF
    rows, k = show.first_injection(path, before=3, after=2)
    assert k == 3 and rows[k][1] == "043f"
    assert [r[0] for r in rows] == ["4.0", "5.0", "6.0", "7.5", "7.0"]
