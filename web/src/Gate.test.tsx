import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Gate } from "./Gate";
import { SIGNED_OUT } from "./api";

vi.mock("./components/MapView", () => ({ MapView: () => null }));

class FakeSource {
  addEventListener() {}
  close() {}
}

let signedIn = false;
const json = (body: unknown, status = 200) =>
  Promise.resolve(new Response(JSON.stringify(body), { status }));

function fakeFetch(input: string, init?: RequestInit): Promise<Response> {
  const path = new URL(input, "http://127.0.0.1").pathname;
  if (path === "/me")
    return json({
      sign_in: true,
      user: signedIn ? { name: "dana", display: "Dana Levi", admin: false } : null,
    });
  if (path === "/login") {
    const { password } = JSON.parse(String(init?.body)) as { password: string };
    if (password !== "pw") return json({ detail: "wrong name or password" }, 401);
    signedIn = true;
    return json({ name: "dana", display: "Dana Levi", admin: false });
  }
  if (path === "/logout") {
    signedIn = false;
    return Promise.resolve(new Response(null, { status: 204 }));
  }
  return json({ detail: "not found" }, 404);
}

beforeEach(() => {
  signedIn = false;
  localStorage.clear();
  vi.stubGlobal("EventSource", FakeSource);
  vi.stubGlobal("fetch", vi.fn(fakeFetch));
});
afterEach(() => vi.unstubAllGlobals());

describe("sign-in", () => {
  it("asks for the company account, then shows the user in place of a typed name", async () => {
    const user = userEvent.setup();
    render(<Gate />);
    await user.type(await screen.findByLabelText("User name"), "dana");
    await user.type(screen.getByLabelText("Password"), "nope");
    await user.click(screen.getByRole("button", { name: "Sign in" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("wrong name or password");
    await user.type(screen.getByLabelText("Password"), "pw");
    await user.click(screen.getByRole("button", { name: "Sign in" }));
    expect(await screen.findByText("Dana Levi")).toBeInTheDocument();
    expect(screen.queryByLabelText("Your name")).toBeNull();

    // The session ends on the server: the sign-in screen comes back.
    window.dispatchEvent(new Event(SIGNED_OUT));
    expect(await screen.findByLabelText("User name")).toBeInTheDocument();
  });
});
