// SPDX-FileCopyrightText: 2026 David Gable <dave.a.gable@gmail.com>
//
// SPDX-License-Identifier: Apache-2.0

// each path segment of a name encoded on its own, so a nested name like
// 'project/name' stays 'project/name' in the URL (not 'project%2Fname'),
// matching the {name:path} FastAPI routes for labs and profiles
export function encodeNamePath(name: string): string {
  return name.split("/").map(encodeURIComponent).join("/");
}
