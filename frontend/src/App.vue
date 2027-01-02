<script setup lang="ts">
import { onMounted, ref, computed } from 'vue'
import {
  Trash2,
  Pencil,
  LogOut,
  MessageSquare,
  Plus,
  PanelLeftClose,
  PanelLeftOpen,
  Eye,
  EyeOff,
  Search,
  X,
} from 'lucide-vue-next'
import { api, clearToken, saveToken, type Conversation, type User } from './api'
import Studio from './Studio.vue'

const user = ref<User | null>(null),
  username = ref(''),
  password = ref(''),
  error = ref('')
const register = ref(false),
  busy = ref(false),
  show = ref(false),
  drawer = ref(false),
  collapsed = ref(false)
// 有登录令牌时先保持空白启动态，避免刷新瞬间先闪一下登录页再跳工作台。
const restoring = ref(Boolean(localStorage.getItem('videomind.access_token')))
// 首个会话的历史消息和视频列表都就绪前，用白色遮罩盖住工作台中间帧。
const booted = ref(false)
const chats = ref<Conversation[]>([]),
  current = ref(''),
  query = ref('')
const active = computed(() => chats.value.find((c) => c.id === current.value))
const matches = computed(() =>
  chats.value.filter((c) => (c.title || '新会话').toLowerCase().includes(query.value.trim().toLowerCase())),
)
const creating = ref(false)
const title = ref('')
const editing = ref('')
const saving = ref(new Set<string>())
function edit(c: Conversation) {
  editing.value = c.id
  title.value = c.title || '新会话'
  error.value = ''
}
const vSelectTitle = {
  mounted(el: HTMLInputElement) {
    el.focus()
    el.select()
  },
}
async function save(c: Conversation) {
  if (editing.value !== c.id) return
  editing.value = ''
  const value = title.value.trim()
  if (!value || value === c.title) return
  const key = epoch
  saving.value.add(c.id)
  try {
    const updated = await api.renameConversation(c.id, value)
    if (key === epoch) Object.assign(c, updated)
  } catch (e) {
    if (key === epoch) fail(e)
  } finally {
    saving.value.delete(c.id)
  }
}
const confirmation = ref<HTMLDialogElement>()
const target = ref<Conversation>()
const deleting = ref(false)
const deleteError = ref('')
function confirmDelete(c: Conversation) {
  target.value = c
  deleteError.value = ''
  confirmation.value?.showModal()
}
async function removeConversation() {
  if (!target.value || deleting.value) return
  const id = target.value.id
  const key = epoch
  deleting.value = true
  deleteError.value = ''
  try {
    await api.deleteConversation(id)
    if (key !== epoch) return
    const index = chats.value.findIndex((c) => c.id === id)
    if (index >= 0) chats.value.splice(index, 1)
    confirmation.value?.close()
    error.value = ''
    if (!matches.value.length) query.value = ''
    if (current.value === id) {
      current.value =
        (query.value ? matches.value[0] : (chats.value[index] ?? chats.value.at(-1)))?.id ?? ''
    }
  } catch (e) {
    if (key !== epoch) return
    if ((e as { status?: number }).status === 401) logout(true)
    else deleteError.value = (e as { status?: number }).status === 409
      ? '会话正在生成回答，完成后可删除。'
      : '删除失败，请检查连接后重试。'
  } finally {
    deleting.value = false
  }
}
let epoch = 0

function toggleMode() {
  register.value = !register.value
  show.value = false
  error.value = ''
}
function toggleHistory() {
  if (window.matchMedia('(max-width: 1050px)').matches) drawer.value = !drawer.value
  else collapsed.value = !collapsed.value
}
function logout(expired = false) {
  epoch++
  target.value = undefined
  void api.logout().catch(() => {})
  clearToken()
  user.value = null
  chats.value = []
  editing.value = current.value = query.value = title.value = password.value = ''
  show.value = drawer.value = register.value = collapsed.value = false
  restoring.value = false
  booted.value = false
  error.value = expired ? '登录已过期，请重新登录。' : ''
}
function fail(e: unknown) {
  if (user.value && (e as { status: number }).status === 401) return logout(true)
  error.value =
    e instanceof TypeError
      ? '无法连接服务，请检查后端是否已启动。'
      : e instanceof Error
        ? e.message
        : '请稍后再试。'
}
function open(id: string) {
  current.value = id
  drawer.value = false
  error.value = ''
}
async function create() {
  if (creating.value) return
  creating.value = true
  const key = epoch
  try {
    const c = await api.createConversation('新会话')
    if (key !== epoch) return
    chats.value.unshift(c)
    query.value = title.value = ''
    current.value = c.id
    if (window.matchMedia('(max-width: 1050px)').matches) drawer.value = true
    collapsed.value = false
    edit(c)
  } catch (e) {
    if (key === epoch) fail(e)
  } finally {
    creating.value = false
  }
}
async function enter(resume = false) {
  if (busy.value) return
  busy.value = true
  error.value = ''
  try {
    if (!resume) {
      const name = username.value.trim()
      if (register.value) await api.register(name, password.value)
      saveToken((await api.login(name, password.value)).access_token)
      password.value = ''
    }
    const [account, list] = await Promise.all([api.me(), api.conversations()])
    user.value = account
    chats.value = list
    booted.value = false
    if (list[0]) open(list[0].id)
  } catch (e) {
    if (resume && (e as { status: number }).status === 401) logout(true)
    else fail(e)
  } finally {
    busy.value = false
    restoring.value = false
  }
}
onMounted(() => {
  if (localStorage.getItem('videomind.access_token')) void enter(true)
  else restoring.value = false
})
</script>

<template>
  <main v-if="restoring" class="boot" aria-busy="true"></main>
  <main v-else-if="!user" class="auth-page">
    <section class="login-box">
      <div class="poster">
        <strong class="wordmark"><span class="logo"></span>VideoMind</strong>
        <div class="poster-copy">
          <span>算法视频学习助手</span>
          <h1>看算法视频，<br />跟着例子走一遍。</h1>
        </div>
        <div class="timeline"><span>00:24</span><i></i><span>01:32</span></div>
      </div>
      <section class="auth-panel">
        <strong class="wordmark"><span class="logo"></span>VideoMind</strong>
        <h2>{{ register ? '创建账户' : '欢迎回来' }}</h2>
        <p>{{ register ? '注册后即可上传视频或粘贴 B 站链接。' : '登录 VideoMind，继续学习。' }}</p>
        <form method="post" class="auth-form" @submit.prevent="enter()">
          <div class="field">
            <label for="username">用户名</label>
            <input
              id="username"
              v-model="username"
              name="username"
              autocomplete="username"
              autocorrect="off"
              autocapitalize="none"
              spellcheck="false"
              required
              minlength="3"
              maxlength="32"
              placeholder="输入用户名"
            />
            <small v-if="register">3–32 位，支持中文、英文、数字、下划线和短横线</small>
          </div>
          <div class="field">
            <label for="password">密码</label>
            <div class="password">
              <input
                id="password"
                v-model="password"
                name="password"
                :type="show ? 'text' : 'password'"
                :autocomplete="register ? 'new-password' : 'current-password'"
                required
                placeholder="输入密码"
              />
              <button type="button" :aria-label="show ? '隐藏密码' : '显示密码'" @click="show = !show">
                <EyeOff v-if="show" /><Eye v-else />
              </button>
            </div>
          </div>
          <p v-if="error" role="alert">{{ error }}</p>
          <button class="primary" :disabled="busy">
            {{ busy ? '请稍候…' : register ? '注册并登录' : '登录' }}
          </button>
        </form>
        <p class="toggle">
          {{ register ? '已有账户？' : '还没有账户？'
          }}<button :disabled="busy" @click="toggleMode">
            {{ register ? '返回登录' : '创建账户' }}
          </button>
        </p>
      </section>
    </section>
  </main>
  <main v-else class="workspace" :class="{ 'aside-collapsed': collapsed }">
    <div v-if="active && !booted" class="boot-mask" aria-busy="true"></div>
    <button v-if="drawer" class="shade" aria-label="收起侧栏" @click="drawer = false"></button>
    <aside
      :class="{ drawer }"
      :inert="collapsed && !drawer ? true : undefined"
      :aria-hidden="collapsed && !drawer ? 'true' : undefined"
    >
      <strong class="wordmark"
        ><span class="logo"></span>VideoMind<button
          class="collapse"
          aria-label="收起会话列表"
          title="收起会话列表"
          @click="toggleHistory()"
        >
          <PanelLeftClose /></button
        ><button
          class="mobile"
          aria-label="收起侧栏"
          @click="drawer = false"
        >
          <X /></button
      ></strong>
      <button class="primary new" :disabled="creating" @click="create"><Plus />新建会话</button>
      <label class="filter">
        <Search aria-hidden="true" />
        <input
          v-model="query"
          type="text"
          placeholder="搜索会话"
          aria-label="搜索会话"
          autocomplete="off"
          spellcheck="false"
        />
        <button v-if="query" type="button" class="clear" aria-label="清空搜索" @click.prevent="query = ''">
          <X />
        </button>
      </label>
      <small>会话记录</small>
      <nav>
        <div v-for="c in matches" :key="c.id" class="conversation" :class="{ current: c.id === current }">
          <form v-if="editing === c.id" @submit.prevent="save(c)">
            <input
              v-select-title
              v-model="title"
              aria-label="编辑会话标题"
              maxlength="64"
              @blur="save(c)"
              @keydown.esc="!$event.isComposing && (editing = '')"
            />
          </form>
          <template v-else>
            <button :aria-current="c.id === current" @click="open(c.id)">
              <MessageSquare /><span>{{ c.title || '新会话' }}</span>
            </button>
            <button
              class="rename"
              :aria-label="'重命名会话 ' + c.title"
              title="重命名"
              :disabled="saving.has(c.id)"
              @click="edit(c)"
            >
              <Pencil />
            </button>
            <button
              class="remove"
              :aria-label="'删除会话 ' + (c.title || '新会话')"
              title="删除会话"
              :disabled="saving.has(c.id) || deleting"
              @click="confirmDelete(c)"
            >
              <Trash2 />
            </button>
          </template>
        </div>
        <small v-if="!matches.length">{{ query ? '没有匹配的会话' : '暂无会话' }}</small>
      </nav>
      <div class="profile">
        <b>{{ user.username[0] }}</b><span>{{ user.username }}</span
        ><button aria-label="退出登录" title="退出登录" @click="logout()"><LogOut /></button>
      </div>
    </aside>
    <dialog
      ref="confirmation"
      class="delete-dialog"
      aria-labelledby="delete-heading"
      aria-describedby="delete-description"
      @cancel="deleting && $event.preventDefault()"
      @close="target = undefined"
    >
      <h3 id="delete-heading">删除会话？</h3>
      <p id="delete-description">
        将永久删除「{{ target?.title || '新会话' }}」的聊天记录，并清理其他会话未使用的视频副本及解析资料。电脑上的原始文件会保留。
      </p>
      <p v-if="deleteError" role="alert">{{ deleteError }}</p>
      <footer>
        <button autofocus :disabled="deleting" @click="confirmation?.close()">取消</button>
        <button class="danger" :disabled="deleting" @click="removeConversation">
          {{ deleting ? '正在删除…' : '确认删除' }}
        </button>
      </footer>
    </dialog>
    <div class="desk">
      <button
        v-if="collapsed"
        type="button"
        class="expand-history"
        aria-label="展开会话列表"
        title="展开会话列表"
        @click="collapsed = false"
      >
        <PanelLeftOpen />
      </button>
      <p v-if="error" role="alert">{{ error }}</p>
      <Studio
        v-if="active"
        :key="active.id"
        :cid="active.id"
        :title="active.title || undefined"
        @expired="logout(true)"
        @ready="booted = true"
        @toggle-history="toggleHistory"
        @logout="logout()"
      />
      <div v-else class="welcome">
        <span class="logo"></span>
        <h2>开始你的第一次对话</h2>
        <p>新建会话后，把视频拖入输入框，或发送 B 站单视频链接和问题。</p>
        <button class="primary" :disabled="creating" @click="create"><Plus />新建会话</button>
      </div>
    </div>
  </main>
</template>
