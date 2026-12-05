function markSection() {
  for (const link of document.querySelectorAll('.sphinxsidebar a[href^="#"]')) {
    if (link.classList.contains('current')) {
      link.setAttribute('aria-current', 'page');
    } else if (link.hash && link.hash === location.hash) {
      link.setAttribute('aria-current', 'location');
    } else {
      link.removeAttribute('aria-current');
    }
  }
}
window.addEventListener('DOMContentLoaded', markSection);
window.addEventListener('hashchange', markSection);
