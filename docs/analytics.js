// Public values from the site's Umami tracking code.
(() => {
  const websiteId = 'c519a9b5-c6be-4b49-a0c2-2b563c5cb305';
  const scriptUrl = 'https://cloud.umami.is/script.js';
  if (location.hostname !== 'hibouwu.github.io' && !document.documentElement.hasAttribute('data-counted-site')) return;

  const tracker = document.createElement('script');
  tracker.src = scriptUrl;
  tracker.dataset.websiteId = websiteId;
  document.head.appendChild(tracker);
})();
