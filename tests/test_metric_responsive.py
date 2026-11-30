"""指标自适应字号的回归测试。

背景：st.metric 的数值字号固定为 2.25rem(36px)，窗口收窄时数字会被裁成
"450,203..." 这样带省略号的残缺文本。views/components.py 用 CSS 容器查询
按值的实际渲染宽度缩放字号，这些用例守住那条逻辑。
"""
import os
import sys
import unittest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from views import components


class TestMetricFontFitting(unittest.TestCase):
    def test_advance_em_matches_browser_measurement(self):
        # 浏览器实测：Source Sans 36px 下 "2026137" 宽 125.25px
        # 125.25 / 36 = 3.4792em（单字符宽度表只保留 4 位小数，误差 ~0.0003em）
        self.assertAlmostEqual(components._text_advance_em("2026137"), 3.4792, places=3)
        self.assertAlmostEqual(components._text_advance_em("1,162,269,780"), 5.7179, places=3)
        self.assertAlmostEqual(components._text_advance_em("2026-11-29"), 4.5980, places=3)

    def test_advance_em_handles_cjk_and_ascii(self):
        # 全角字符按 1em 估算
        self.assertAlmostEqual(components._text_advance_em("期号"), 2.0, places=4)
        self.assertAlmostEqual(components._text_advance_em("奖池累计金额"), 6.0, places=4)
        # 未标定的 ASCII 走兜底值
        self.assertAlmostEqual(components._text_advance_em("A"), components._DEFAULT_ADVANCE, places=4)

    def test_advance_em_longer_text_is_wider(self):
        self.assertGreater(
            components._text_advance_em("1,162,269,780"),
            components._text_advance_em("450,203,166"),
        )

    def test_fit_css_uses_container_query_and_clamps(self):
        css = components._fit_font_size_css("metric_pool", "1,162,269,780")
        self.assertIn("container-type: inline-size", css)
        self.assertIn("100cqi", css)
        self.assertIn("clamp(", css)
        # 字号上限与 Streamlit 默认值一致（2.25rem），宽屏时不会变小
        self.assertIn("2.25rem", css)
        # 换行而不是截断标签
        self.assertIn("white-space: normal", css)
        self.assertIn("text-overflow: clip", css)

    def test_fit_css_scales_with_value_width(self):
        """值越长，同样的容器宽度下算出的字号越小。"""
        css_long = components._fit_font_size_css("k", "1,162,269,780")
        css_short = components._fit_font_size_css("k", "2026137")
        self.assertNotEqual(css_long, css_short)
        # 除数更大 => 同样的 cqi 得到的字号更小
        self.assertGreater(
            float(css_long.split("/ ")[1].split(")")[0]),
            float(css_short.split("/ ")[1].split(")")[0]),
        )

    def test_fit_css_handles_empty_value(self):
        """空值不应产生除零的 CSS。"""
        css = components._fit_font_size_css("k", "")
        divisor = float(css.split("/ ")[1].split(")")[0])
        self.assertGreater(divisor, 0)


if __name__ == '__main__':
    unittest.main()
