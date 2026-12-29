"""Exercise the recovery gate against a local Chromium fixture. No live model."""
import asyncio

from stream_cua.cdp_browser import CdpStreamBrowser
from stream_cua.model_client import BaseStreamClient
from stream_cua.runner import StreamCuaRunner

URL = "https://editor.example.test/"
HTML = """<!doctype html>
<style>body{font:24px sans-serif;padding:40px}input{font-size:24px}</style>
<label>Label <input aria-label="Label" autofocus></label><output></output>
<script>
window.tries=[];
document.querySelector("input").onkeydown=e=>{
  if(e.key==="Enter"){
    window.tries.push(e.target.value);
    if(e.target.value==="ready") document.querySelector("output").textContent="Saved";
  }
};
</script>"""


class Script(BaseStreamClient):
    def __init__(self, enabled):
        super().__init__()
        self.enabled = enabled
        self.step = 0

    async def stream_chat(self, messages, **kwargs):
        self.step += 1
        cue = "[RECOVERY]" in messages[-1]["content"][0]["text"]
        assert cue == (self.enabled and self.step in (3,4))
        if self.step == 5:
            yield 'DONE "saved"'
        else:
            yield "CLICK e1\n"
            yield 'TYPE e1 "ready"\n' if self.step == 4 else 'TYPE e1 "draft"\n'
            yield "KEY Enter\n"


async def check(enabled):
    browser = CdpStreamBrowser(width=1024, height=576, headless=True)
    try:
        await browser.start()
        async def serve(route):
            if route.request.url == URL:
                await route.fulfill(body=HTML, content_type='text/html')
            else:
                await route.abort()
        await browser.page.route('**/*', serve)
        runner = StreamCuaRunner(browser, Script(enabled), enable_recovery=enabled,
                                 max_steps=5, max_lower_turns=3, sash_v3=True)
        result = await asyncio.wait_for(runner.run("Save the label", URL), timeout=20)
        events = await browser.page.evaluate("window.tries")
        assert events == ["draft"] * (2 if enabled else 3) + ["ready"], events
        assert result.success and await browser.page.locator("output").inner_text() == "Saved"
        withheld = sum(bool(t.recovery.get('blocked')) for t in result.turns)
        assert withheld == int(enabled)
        print("enabled",enabled,"real page events",events,"withheld",withheld,
              "total actions",result.total_actions,"final state Saved")
    finally:
        await browser.close()


async def main():
    await check(False)
    await check(True)


if __name__ == "__main__":
    asyncio.run(main())
