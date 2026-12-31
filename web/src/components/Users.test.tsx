import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Account } from "../api";
import { ChangePassword, Users } from "./Users";

let users: Account[] = [];
let sent: { method: string; path: string; body: unknown }[] = [];
const json = (body: unknown, status = 200) =>
  Promise.resolve(new Response(JSON.stringify(body), { status }));
const done = () => Promise.resolve(new Response(null, { status: 204 }));

function fakeFetch(input: string, init?: RequestInit): Promise<Response> {
  const path = new URL(input, "http://127.0.0.1").pathname;
  const method = init?.method ?? "GET";
  const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : undefined;
  if (method === "GET") return json(users);
  sent.push({ method, path, body });
  if (path === "/me/password")
    return body?.old === "right old one"
      ? done()
      : json({ detail: "the old password is wrong" }, 403);
  if (method === "POST") {
    if (body?.name === "noa" && !body.again)
      return json({ detail: "there was a user noa before, whose jobs are still here" }, 410);
    if (users.some((u) => u.name === body?.name))
      return json({ detail: "there is already a user dana" }, 409);
    users = [...users, body as unknown as Account];
  }
  if (method === "DELETE") users = users.filter((u) => !path.endsWith(`/${u.name}`));
  return done();
}

beforeEach(() => {
  users = [{ name: "boss", display: "The Boss", admin: true }];
  sent = [];
  vi.stubGlobal("fetch", vi.fn(fakeFetch));
  HTMLDialogElement.prototype.showModal = function (this: HTMLDialogElement) {
    this.open = true;
  };
});
afterEach(() => vi.unstubAllGlobals());

describe("the Users screen", () => {
  it("adds a user, resets, promotes and removes them, but not oneself", async () => {
    const user = userEvent.setup();
    render(<Users me="boss" onClose={() => undefined} />);
    expect(await screen.findByText("The Boss")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Remove The Boss" })).toBeNull();

    await user.click(screen.getByRole("button", { name: "Add a user" }));
    await user.type(screen.getByLabelText("User name"), "Dana");
    await user.type(screen.getByLabelText("Full name"), "Dana Levi");
    await user.type(screen.getByLabelText("First password"), "too short");
    expect(screen.getByRole("button", { name: "Add a user" })).toBeDisabled();
    await user.type(screen.getByLabelText("First password"), " no more");
    await user.click(screen.getByRole("button", { name: "Add a user" }));
    expect(await screen.findByText("Dana Levi")).toBeInTheDocument();
    expect(sent.pop()?.body).toEqual({
      name: "dana",
      display: "Dana Levi",
      password: "too short no more",
      admin: false,
      again: false,
    });

    await user.click(screen.getByRole("button", { name: "Make Dana Levi an administrator" }));
    expect(sent.pop()).toEqual({
      method: "PATCH",
      path: "/admin/users/dana",
      body: { admin: true },
    });
    await user.click(await screen.findByRole("button", { name: "New password for Dana Levi" }));
    await user.type(screen.getByLabelText("New password"), "a fresh password");
    await user.click(screen.getByRole("button", { name: "Save password" }));
    vi.stubGlobal("confirm", () => true);
    await user.click(await screen.findByRole("button", { name: "Remove Dana Levi" }));
    expect(sent.map((s) => s.body)).toEqual([{ password: "a fresh password" }, undefined]);
    await vi.waitFor(() => expect(screen.queryByText("Dana Levi")).toBeNull());
  });

  it("says why a user cannot be added", async () => {
    users = [{ name: "dana", display: "Dana Levi", admin: false }];
    const user = userEvent.setup();
    render(<Users me="boss" onClose={() => undefined} />);
    await user.click(screen.getByRole("button", { name: "Add a user" }));
    await user.type(screen.getByLabelText("User name"), "dana");
    await user.type(screen.getByLabelText("Full name"), "Another Dana");
    await user.type(screen.getByLabelText("First password"), "long enough now");
    await user.click(screen.getByRole("button", { name: "Add a user" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("already a user dana");
  });
});

describe("a removed user's name", () => {
  it("goes only to the same person, who gets the jobs back", async () => {
    const user = userEvent.setup();
    render(<Users me="boss" onClose={() => undefined} />);
    await user.click(screen.getByRole("button", { name: "Add a user" }));
    await user.type(screen.getByLabelText("User name"), "noa");
    await user.type(screen.getByLabelText("Full name"), "Noa Cohen");
    await user.type(screen.getByLabelText("First password"), "long enough now");
    await user.click(screen.getByRole("button", { name: "Add a user" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("jobs are still here");
    await user.click(screen.getByRole("checkbox", { name: /same person as the noa removed/ }));
    await user.click(screen.getByRole("button", { name: "Add a user" }));
    expect(await screen.findByText("Noa Cohen")).toBeInTheDocument();
  });
});

describe("one's own password", () => {
  it("needs the old one, and the new one twice", async () => {
    const user = userEvent.setup();
    render(<ChangePassword onClose={() => undefined} />);
    const save = screen.getByRole("button", { name: "Save password" });
    await user.type(screen.getByLabelText("Password now"), "a wrong one");
    await user.type(screen.getByLabelText("New password"), "my own password");
    await user.type(screen.getByLabelText("New password again"), "my other");
    expect(screen.getByText("The two new passwords are not the same.")).toBeInTheDocument();
    expect(save).toBeDisabled();
    await user.clear(screen.getByLabelText("New password again"));
    await user.type(screen.getByLabelText("New password again"), "my own password");
    await user.click(save);
    expect(await screen.findByRole("alert")).toHaveTextContent("old password is wrong");
    await user.clear(screen.getByLabelText("Password now"));
    await user.type(screen.getByLabelText("Password now"), "right old one");
    await user.click(save);
    expect(await screen.findByRole("status")).toHaveTextContent("Your password is changed");
  });
});
