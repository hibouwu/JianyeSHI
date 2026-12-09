export default {
  fetch(request, env) {
    // Serve both domains through the same Worker and its existing article totals.
    return env.BLOG.fetch(request);
  },
};
