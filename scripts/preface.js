// The cover uses a native disclosure so the contents also work without scripts.
(() => {
  const contents = document.querySelector(".home-contents");
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && contents.open) {
      contents.open = false;
      contents.querySelector("summary").focus();
    }
  });
  document.addEventListener("click", event => {
    if (!contents.contains(event.target) || event.target.closest("a")) contents.open = false;
  });
  document.addEventListener("focusin", event => {
    if (!contents.contains(event.target)) contents.open = false;
  });
})();
