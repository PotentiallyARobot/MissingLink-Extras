"""Browser regression tests for the embedded Studio editors, without a GPU or server."""
import unittest
from pathlib import Path

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None


def editor_page(script, modal):
    source = Path(__file__).with_name(script).read_text(encoding="utf-8")
    page = source.split('PAGE = r"""', 1)[1]
    css = page.split('<style>', 1)[1].split('</style>', 1)[0]
    start = source.index(f'<div id={modal} ')
    end = source.index('\n    </div>', start)
    return f'<!doctype html><style>{css}</style>{source[start:end]}</div>'


@unittest.skipUnless(sync_playwright, "Requires Playwright and Chromium")
class TrimLayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        playwright = sync_playwright().start()
        cls.addClassCleanup(playwright.stop)
        cls.browser = playwright.chromium.launch()
        cls.addClassCleanup(cls.browser.close)

    def test_trim_controls_stay_reachable(self):
        page = self.browser.new_page()
        self.addCleanup(page.close)
        for script, modal in [
            ("h3_studio_3.py", "ref_video_modal"),
            ("h3_studio_3.py", "clip_trim_modal"),
            ("h3_studio_l40s.py", "clip_trim_modal"),
        ]:
            page.set_content(editor_page(script, modal))
            page.locator(".uimodal").evaluate("el => el.classList.add('show')")
            page.locator("video").evaluate("v => v.style.aspectRatio = '9 / 16'")
            for width, height in [(1258, 386), (1280, 720), (1440, 900), (760, 360),
                                  (640, 320), (390, 844), (320, 480)]:
                with self.subTest(script=script, modal=modal, viewport=(width, height)):
                    page.set_viewport_size({"width": width, "height": height})
                    result = page.evaluate("""() => {
                        const body = document.querySelector('.uibody');
                        const dialog = document.querySelector('.trimdialog');
                        const rect = dialog.getBoundingClientRect();
                        const actions = dialog.querySelectorAll('.uihead button, .uiactions button');
                        return {
                            fits: rect.top >= 0 && rect.left >= 0 &&
                                  rect.bottom <= innerHeight && rect.right <= innerWidth,
                            reachable: [...actions].every(button => {
                                const r = button.getBoundingClientRect();
                                return document.elementFromPoint(r.x+r.width/2, r.y+r.height/2) === button;
                            }),
                            overflowX: body.scrollWidth - body.clientWidth,
                            overflowY: body.scrollHeight - body.clientHeight,
                            scrollable: getComputedStyle(body).overflowY === 'auto'
                        };
                    }""")
                    self.assertTrue(result["fits"] and result["reachable"], result)
                    self.assertEqual(result["overflowX"], 0)
                    if (width, height) in [(1258, 386), (1280, 720), (1440, 900)]:
                        self.assertEqual(result["overflowY"], 0)
                    elif result["overflowY"]:
                        self.assertTrue(result["scrollable"])

    def test_decimal_entry_and_opt_in_matching(self):
        page = self.browser.new_page(viewport={"width": 1258, "height": 386})
        self.addCleanup(page.close)
        source = Path(__file__).with_name("h3_studio_3.py").read_text(encoding="utf-8")
        page.set_content(editor_page("h3_studio_3.py", "ref_video_modal") + """
            <input id=width value=768><input id=height value=768>
            <input id=duration value=15><input id=playback_speed value=1.5>
            <input id=length_mode value=frames><input id=frames value=362>
            <input type=checkbox id=ref_follow><div id=ref_follow_details></div>
            <input id=ref_first_guide value=0><input id=ref_last_guide value=2>
            <video id=ref_video_preview_1></video>
            <div id=ref_video_trim_label_1></div>
        """)
        start = source.index("    function releaseRefVideoURL(")
        end = source.index("    $('ref_video_assign_frame').onclick", start)
        page.add_script_tag(content="""
            const $=id=>document.getElementById(id), say=()=>{}, updateDur=()=>{};
            const _managedOutputState=()=>({});
        """ + source[source.index("    function snap32("):source.index("    function fitCanvas(")]
            + source[source.index("    function snapFrames("):source.index("    function updateDur(")]
            + source[start:end] + """
            Object.defineProperties($('ref_video_editor'),{
              videoWidth:{value:569},videoHeight:{value:320}
            });
            function openDraft(){
              REF_VIDEO_MODAL_INDEX=1;
              REF_VIDEO_MODAL_DRAFT={start:0,end:30,duration:30};
              $('ref_video_start_num').value=0;
              $('ref_video_end_num').value=30;
              $('ref_video_modal').classList.add('show');
              syncRefVideoEditor();
            }
        """)
        for match in ("off", "match", "follow"):
            if match == "follow":
                page.locator("#ref_follow").check()
                self.assertEqual(page.locator("#ref_first_guide").input_value(), "1")
                self.assertEqual(page.locator("#ref_last_guide").input_value(), "0")
            page.evaluate("openDraft()")
            stop = page.locator("#ref_video_end_num")
            stop.select_text()
            stop.press_sequentially("6.98")
            self.assertEqual(stop.input_value(), "6.98")
            if match == "match":
                page.locator("#ref_video_match").check()
            if match == "follow":
                self.assertTrue(page.locator("#ref_video_match").is_checked())
                self.assertTrue(page.locator("#ref_video_match").is_disabled())
            page.locator("#ref_video_modal_apply").click(timeout=2000)
            self.assertIn("0.00–6.98", page.locator("#ref_video_trim_label_1").text_content())
            values = [page.locator("#" + field).input_value() for field in
                      ("duration", "width", "height", "playback_speed", "frames", "length_mode")]
            self.assertEqual(values, ["6.98", "1024", "576", "1", "175", "seconds"] if match != "off"
                             else ["15", "768", "768", "1.5", "362", "frames"])
        page.locator("#ref_follow").uncheck()
        self.assertEqual(page.locator("#ref_first_guide").input_value(), "0")
        self.assertEqual(page.locator("#ref_last_guide").input_value(), "2")


if __name__ == "__main__":
    unittest.main()
