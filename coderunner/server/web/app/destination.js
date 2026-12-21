// The daemon resolves the current model at send time, even if a window has stale status.
// Only retry its explicit preflight rejection. A network error may mean the task already started.
export function reviewRemote(path, options, response, data) {
  if (response.status !== 409 || !data?.remote_review || !data.destination) return;
  if (path !== "/api/tasks" && path !== "/api/chat" && !/^\/api\/schedules\/\d+\/run$/.test(path)) return;
  const task = JSON.parse(options.body);
  if (task.confirm_remote || task.remote_review) return;
  const count = task.attachments?.length || 0;
  const files = count ? `, ${count} attached file${count === 1 ? "" : "s"},` : "";
  const warning = `Send this request to ${data.destination}?\n\nThis shares your message${files} and relevant chat history. The model may also receive file contents, recognized text, web pages and other tool results used for this task. API charges may apply.`;
  if (!window.confirm(warning)) throw new Error("Nothing was sent to the remote model.");
  return {...options, body: JSON.stringify({...task, confirm_remote: true, remote_review: data.remote_review})};
}

// All entry points must describe the endpoint, not just its wire protocol.
export function destination(status) {
  const remote = status?.remote;
  let host = "";
  try { host = new URL(remote ? remote.base_url : status?.model?.base_url).hostname.replace(/^\[|\]$/g, ""); }
  catch { host = remote?.host || ""; }
  if (remote?.provider === "anthropic")
    return {kind: "remote", label: "Claude API", target: "Anthropic", cloud: true};
  if (host.toLowerCase().replace(/\.$/, "") === "api.openai.com" || (remote?.hosted && !host))
    return {kind: "remote", label: "OpenAI API", target: "OpenAI", cloud: true};
  if (remote?.hosted)
    return {kind: "remote", label: host, target: host, cloud: true};
  const local = !host || ["localhost", "127.0.0.1", "::1", "host.docker.internal"].includes(host) || host.endsWith(".localhost");
  if (remote || !local)
    return {kind: "server", label: host || "Model server", target: host || "your model server", cloud: false};
  return {kind: "local", label: status?.os === "mac" ? "On this Mac" : "On this computer", cloud: false};
}
