const { test, expect } = require('@playwright/test');

async function openStudio(page) {
  await page.route('https://fonts.googleapis.com/**', (route) => route.abort());
  await page.route('https://fonts.gstatic.com/**', (route) => route.abort());
  await page.goto('/', { waitUntil: 'domcontentloaded' });
  await expect(page.getByRole('link', { name: 'Playground' })).toBeVisible();
  await expect(page).toHaveURL(/\/overview$/);
}

async function openPlayground(page) {
  await openStudio(page);
  await page.getByRole('link', { name: 'Playground' }).click();
  await expect(page).toHaveURL(/\/playground$/);
  await expect(page.locator('#chat-tab')).toBeVisible();

  const panel = page.locator('#advanced-params-panel');
  if (await panel.evaluate((element) => element.classList.contains('collapsible--collapsed'))) {
    await page.locator('#advanced-params-trigger').click();
  }

  await page.waitForFunction(() => {
    const control = document.querySelector('#param-enable-thinking');
    return Boolean(window.localLlmThinkingControls)
      && control?.dataset?.thinkingMode === 'switchable';
  });
  await expect(page.locator('#param-enable-thinking')).toBeEnabled();
  await expect(page.locator('#param-show-thinking')).toBeEnabled();
}

async function setCheckbox(page, selector, checked) {
  const control = page.locator(selector);
  await control.evaluate((element, value) => {
    element.checked = value;
    element.dispatchEvent(new Event('input', { bubbles: true }));
    element.dispatchEvent(new Event('change', { bubbles: true }));
  }, checked);
  if (checked) await expect(control).toBeChecked();
  else await expect(control).not.toBeChecked();
}

async function sendMessage(page, text = 'What is 17 + 25?') {
  const requestPromise = page.waitForRequest((request) => {
    const url = new URL(request.url());
    return request.method() === 'POST' && url.pathname === '/v1/chat/completions';
  });
  await page.locator('#chat-textarea').fill(text);
  await page.locator('#send-chat-btn').click();
  const request = await requestPromise;
  await expect(page.locator('#typing-status')).toBeHidden();
  return request.postDataJSON();
}

test('control-plane routes stay in-document and survive refresh and browser history', async ({ page }) => {
  await openStudio(page);
  const navigation = page.locator('.control-plane-navigation');
  const links = navigation.getByRole('link');
  await expect(links).toHaveCount(8);
  await expect(navigation.getByRole('link', { name: 'Video Studio' })).toBeVisible();

  const overview = navigation.getByRole('link', { name: 'Overview' });
  const models = navigation.getByRole('link', { name: 'Models & Runtimes' });
  await expect(overview).toHaveAttribute('aria-current', 'page');

  await page.evaluate(() => {
    window.__korgisNavigationDocumentToken = 'same-document';
  });

  await models.focus();
  await page.keyboard.press('Enter');
  await expect(page).toHaveURL(/\/models$/);
  await expect(models).toHaveAttribute('aria-current', 'page');
  await expect(page.locator('#registry-tab')).toBeVisible();
  await expect.poll(() => page.evaluate(() => window.__korgisNavigationDocumentToken)).toBe('same-document');

  await page.goBack();
  await expect(page).toHaveURL(/\/overview$/);
  await expect(overview).toHaveAttribute('aria-current', 'page');
  await expect(page.locator('#overview-tab')).toBeVisible();
  await expect.poll(() => page.evaluate(() => window.__korgisNavigationDocumentToken)).toBe('same-document');

  await models.click();
  await expect(page).toHaveURL(/\/models$/);
  await page.reload({ waitUntil: 'domcontentloaded' });
  await expect(page).toHaveURL(/\/models$/);
  await expect(page.getByRole('link', { name: 'Models & Runtimes' })).toHaveAttribute('aria-current', 'page');
  await expect(page.locator('#registry-tab')).toBeVisible();
});

test('switchable thinking sends an explicit OFF request', async ({ page }) => {
  await openPlayground(page);
  await setCheckbox(page, '#param-enable-thinking', false);
  await setCheckbox(page, '#param-show-thinking', false);

  const payload = await sendMessage(page);
  expect(payload.enable_thinking).toBe(false);
  expect(payload.show_thinking).toBe(false);
  await expect(page.locator('#chat-messages-container')).toContainText('42');
  await expect(page.locator('#chat-messages-container')).not.toContainText('private reasoning');
});

test('thinking can execute while reasoning stays hidden', async ({ page }) => {
  await openPlayground(page);
  await setCheckbox(page, '#param-enable-thinking', true);
  await setCheckbox(page, '#param-show-thinking', false);

  const payload = await sendMessage(page);
  expect(payload.enable_thinking).toBe(true);
  expect(payload.show_thinking).toBe(false);
  await expect(page.locator('#chat-messages-container')).toContainText('42');
  await expect(page.locator('#chat-messages-container')).not.toContainText('private reasoning');
});

test('structured JSON never mixes hidden reasoning into application output', async ({ page }) => {
  await openPlayground(page);
  await setCheckbox(page, '#param-enable-thinking', true);
  await setCheckbox(page, '#param-show-thinking', false);
  await setCheckbox(page, '#param-force-json', true);

  const payload = await sendMessage(page, 'Return one JSON object.');
  expect(payload.enable_thinking).toBe(true);
  expect(payload.show_thinking).toBe(false);
  expect(payload.response_format).toEqual({ type: 'json_object' });
  await expect(page.locator('#chat-messages-container')).toContainText('{"answer":42}');
  await expect(page.locator('#chat-messages-container')).not.toContainText('private reasoning');
});

test('typed API failures render a useful UI error instead of object coercion', async ({ page }) => {
  await openPlayground(page);
  await page.route('**/v1/chat/completions', async (route) => {
    await route.fulfill({
      status: 502,
      contentType: 'application/json',
      body: JSON.stringify({
        detail: {
          code: 'invalid_model_output',
          message: 'Structured output is invalid model JSON.',
          retryable: false,
          details: {},
        },
      }),
    });
  });

  await page.locator('#chat-textarea').fill('Return JSON.');
  await page.locator('#send-chat-btn').click();
  await expect(page.locator('#chat-messages-container')).toContainText('Structured output is invalid model JSON.');
  await expect(page.locator('#chat-messages-container')).not.toContainText('[object Object]');
});

test('general-purpose evaluation sends and records reasoning OFF', async ({ page }) => {
  await openStudio(page);
  await page.getByRole('link', { name: 'Benchmark & Evaluation' }).click();
  await expect(page).toHaveURL(/\/evaluations$/);

  const testSet = page.locator('[data-evaluation-test-set]');
  const samples = page.locator('[data-evaluation-samples]');
  const policy = page.locator('[data-evaluation-reasoning-policy]');
  await expect(testSet).toBeVisible();
  await testSet.selectOption('general-purpose::1.0.0');
  await samples.selectOption('10');
  await expect(policy).toHaveValue('off');

  const requestPromise = page.waitForRequest((request) => {
    const url = new URL(request.url());
    return request.method() === 'POST' && url.pathname === '/api/v1/evaluation/runs';
  });
  await page.locator('[data-evaluation-start]').click();
  const request = await requestPromise;
  const payload = request.postDataJSON();

  expect(payload).toMatchObject({
    model: 'e2e-switchable',
    test_set_id: 'general-purpose',
    test_set_version: '1.0.0',
    sample_count: 10,
    seed: 0,
    reasoning_policy: 'off',
  });

  await expect(page.locator('[data-evaluation-reasoning-profile]')).toContainText(
    'off requested → off effective'
  );
});
