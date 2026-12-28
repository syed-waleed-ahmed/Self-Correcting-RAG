// Runs before the first paint, so that a reader's own theme never flashes in the other one.
// A file of its own, because a strict Content-Security-Policy does not have to allow it.
try {
  var theme = localStorage.getItem("scrag.theme");
  if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;
} catch (e) {}
