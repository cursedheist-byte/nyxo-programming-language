/* NYXO static site: small progressive enhancements only. No analytics, no network calls. */
(function () {
  "use strict";

  var toggle = document.querySelector(".nav-toggle");
  var nav = document.getElementById("site-nav");
  if (toggle && nav) {
    toggle.addEventListener("click", function () {
      var open = nav.classList.toggle("open");
      toggle.setAttribute("aria-expanded", open ? "true" : "false");
    });
  }

  function addCopyButtons() {
    if (!navigator.clipboard) return;
    var blocks = document.querySelectorAll(".code-block pre");
    blocks.forEach(function (pre) {
      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "copy-btn";
      btn.textContent = "Copy";
      btn.setAttribute("aria-label", "Copy code to clipboard");
      var timer = null;
      btn.addEventListener("click", function () {
        var text = pre.innerText.replace(/\r\n/g, "\n");
        navigator.clipboard.writeText(text).then(
          function () {
            btn.textContent = "Copied";
            if (timer) window.clearTimeout(timer);
            timer = window.setTimeout(function () {
              btn.textContent = "Copy";
            }, 1600);
          },
          function () {
            btn.textContent = "Copy failed";
          }
        );
      });
      pre.parentElement.appendChild(btn);
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", addCopyButtons);
  } else {
    addCopyButtons();
  }
})();
